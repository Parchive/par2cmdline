//  This file is part of par2cmdline (a PAR 2.0 compatible file verification and
//  repair tool). See http://parchive.sourceforge.net for details of PAR 2.0.
//
//  Copyright (c) 2026 Michael Nightingale
//
//  par2cmdline is free software; you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation; either version 2 of the License, or
//  (at your option) any later version.
//
//  par2cmdline is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//  GNU General Public License for more details.
//
//  You should have received a copy of the GNU General Public License
//  along with this program; if not, write to the Free Software
//  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA

#include "libpar2internal.h"
#include "packetreader.h"

namespace par2
{

#ifdef _MSC_VER
#ifdef _DEBUG
#undef THIS_FILE
static char THIS_FILE[]=__FILE__;
#define new DEBUG_NEW
#endif
#endif

namespace
{

// A packet found by its magic and length, and what checking its hash found
struct FoundPacket
{
  enum State {unchecked, cancelled, invalid, valid};

  u64           offset = 0;
  PACKET_HEADER header;
  State         state = unchecked;

  // Where the packet ends if its header is right
  u64 End(void) const {return offset + header.length;}
};

// Reads the packets of a file a window at a time. The packets of a window are
// found assuming that each ends where its header says, read in one go into at
// most budget bytes, and checked on the pool. They are kept in file order up to
// the first that fails, and the search resumes one byte past that one, reusing
// what was checked beyond it.
class PacketReader
{
public:
  PacketReader(DiskFile &file, const PacketReadSettings &settings);

  PacketsRead Read(void);

private:
  bool IsCancelled(void) const {return settings.cancelled.load(std::memory_order_relaxed);}

  // Fill the window with the packets found from offset on, false when there are
  // none
  bool FindWindow(void);
  // Check the packets of the window, on the pool if it can be read in one go
  void CheckWindow(void);
  // Keep the packets of the window up to the first that fails, and move offset
  // to where the search resumes
  void KeepWindow(void);

  // Find the first packet from there on whose header has the magic and a usable
  // length, false when there is none
  bool Find(u64 from, FoundPacket &found);
  // Move from to the first place from there on which has the magic, false when
  // there is none
  bool FindMagic(u64 &from, PACKET_HEADER &header);
  // Check a packet's hash, from data when it holds the whole packet. Safe to
  // run on several packets at once when it does.
  void Check(FoundPacket &found, const u8 *data);
  bool HashIsCorrect(const FoundPacket &found, const u8 *data, MD5Stream &md5);
  // Keep a checked packet, false if the reading cannot go on from its end
  bool Keep(const FoundPacket &found);
  // Load a packet, false if it is not of a type the set uses
  bool Load(const FoundPacket &found, LoadedPacket &packet);

  // Count the bytes before this offset towards progress
  void CountTo(u64 reached);

  DiskFile                 &file;
  const PacketReadSettings &settings;
  const u64                 filesize;

  // What is read through when there is no window in memory, at most a quarter
  // of the budget
  const size_t                buffersize;
  const std::unique_ptr<u8[]> buffer;

  PacketsRead read;
  u64         offset = 0;   // Where the next packet is searched for from
  u64         counted = 0;  // Bytes counted towards progress

  std::vector<FoundPacket> window;
  u64                      windowbytes = 0;     // The most it may span to be read in one go
  std::unique_ptr<u8[]>    windowdata;
  u64                      windowcapacity = 0;

  // The packet which did not fit in the last window, and where the search which
  // found it began
  FoundPacket following;
  u64         followingfrom = ~(u64)0;

  // What was found of the packets beyond one which failed, by their offset
  std::map<u64, FoundPacket::State> checked;

  // The streams not in use, one taken for each packet checked
  std::vector<std::unique_ptr<MD5Stream> > idle;
  std::mutex                               idlemutex;
};

PacketReader::PacketReader(DiskFile &file, const PacketReadSettings &settings)
: file(file)
, settings(settings)
, filesize(file.FileSize())
, buffersize((size_t)std::min<u64>(filesize, std::min<u64>(1048576, std::max<u64>(65536, settings.budget / 4))))
, buffer(new u8[buffersize])
{
}

PacketsRead PacketReader::Read(void)
{
  while (read.ending == PacketsRead::atend && offset + sizeof(PACKET_HEADER) <= filesize)
  {
    if (IsCancelled())
    {
      read.ending = PacketsRead::cancelled;
      break;
    }

    if (!FindWindow())
      break;

    CheckWindow();
    KeepWindow();
  }

  CountTo(read.ending == PacketsRead::cancelled ? offset : filesize);

  if (read.ending == PacketsRead::atend && file.ReadFailed())
    read.ending = PacketsRead::failed;

  return std::move(read);
}

bool PacketReader::FindWindow(void)
{
  const size_t most = settings.pool ? PACKET_WINDOW_PACKETS : 1;

  window.clear();

  u64 next = offset;
  FoundPacket found;
  while (window.size() < most && Find(next, found))
  {
    if (window.empty())
    {
      // Room for a few packets the size of the first for each thread
      const u64 threads = settings.pool ? std::min<u64>(settings.pool->ThreadCount(), PACKET_WINDOW_THREADS) : 0;
      windowbytes = std::min<u64>(settings.budget > buffersize ? settings.budget - buffersize : 0,
                                  std::max<u64>(PACKET_WINDOW_MIN_SLOT, found.header.length)
                                  * threads * PACKET_WINDOW_PER_THREAD);
    }
    else if (found.End() - window.front().offset > windowbytes)
    {
      following = found;
      followingfrom = next;
      break;
    }

    const auto earlier = checked.find(found.offset);
    if (earlier != checked.end())
      found.state = earlier->second;

    window.push_back(found);
    next = found.End();
  }

  return !window.empty();
}

void PacketReader::CheckWindow(void)
{
  const u64 start = window.front().offset;
  const u64 span = window.back().End() - start;

  bool inmemory = false;
  if (settings.pool && span <= windowbytes)
  {
    if (windowcapacity < span)
    {
      windowdata.reset();
      windowdata.reset(new u8[(size_t)windowbytes]);
      windowcapacity = windowbytes;
    }

    inmemory = file.Read(start, windowdata.get(), (size_t)span);
  }

  if (inmemory)
  {
    auto check = [&](const size_t i) {Check(window[i], &windowdata[(size_t)(window[i].offset - start)]);};

    TaskPool::Batch batch;
    settings.pool->Submit(batch, 0, window.size(), check);
    settings.pool->Wait(batch);
  }
  else
  {
    for (FoundPacket &found : window)
      Check(found, 0);
  }
}

void PacketReader::KeepWindow(void)
{
  size_t kept = 0;
  while (kept < window.size() && Keep(window[kept]))
    ++kept;

  for (size_t i = kept + 1; i < window.size(); ++i)
  {
    if (window[i].state != FoundPacket::cancelled)
      checked[window[i].offset] = window[i].state;
  }
  checked.erase(checked.begin(), checked.lower_bound(offset));
}

bool PacketReader::Find(u64 from, FoundPacket &found)
{
  if (from == followingfrom)
  {
    found = following;
    return true;
  }

  for (; from + sizeof(PACKET_HEADER) <= filesize; ++from)
  {
    if (!file.Read(from, &found.header, sizeof(found.header)))
      return false;

    if (packet_magic != found.header.magic && !FindMagic(++from, found.header))
      return false;

    const u64 length = found.header.length;
    if (length >= sizeof(PACKET_HEADER) && length % 4 == 0 && length <= filesize - from)
    {
      found.offset = from;
      found.state = FoundPacket::unchecked;
      return true;
    }
  }

  return false;
}

bool PacketReader::FindMagic(u64 &from, PACKET_HEADER &header)
{
  while (from + sizeof(PACKET_HEADER) <= filesize)
  {
    const size_t want = (size_t)std::min((u64)buffersize, filesize - from);
    if (!file.Read(from, buffer.get(), want))
      return false;

    const u8 *current = buffer.get();
    const u8 *limit = &buffer[want - sizeof(PACKET_HEADER)];
    while (current <= limit && packet_magic != ((const PACKET_HEADER*)current)->magic)
      ++current;

    from += current - buffer.get();
    if (current <= limit)
    {
      memcpy(&header, current, sizeof(header));
      return true;
    }
  }

  return false;
}

void PacketReader::Check(FoundPacket &found, const u8 *data)
{
  if (found.state != FoundPacket::unchecked)
    return;

  if (IsCancelled())
  {
    found.state = FoundPacket::cancelled;
    return;
  }

  std::unique_ptr<MD5Stream> md5;
  {
    std::lock_guard<std::mutex> lock(idlemutex);
    if (idle.empty())
      idle.push_back(NewMD5Stream(settings.backends));

    md5 = std::move(idle.back());
    idle.pop_back();
  }

  found.state = HashIsCorrect(found, data, *md5) ? FoundPacket::valid : FoundPacket::invalid;

  std::lock_guard<std::mutex> lock(idlemutex);
  idle.push_back(std::move(md5));
}

bool PacketReader::HashIsCorrect(const FoundPacket &found, const u8 *data, MD5Stream &md5)
{
  const PACKET_HEADER &header = found.header;

  // The hash leaves out the fields before the set ID
  md5.Reset();
  md5.Update(&header.setid, sizeof(header)-offsetof(PACKET_HEADER, setid));

  if (data)
  {
    md5.Update(data + sizeof(header), (size_t)(header.length - sizeof(header)));
  }
  else
  {
    u64 current = found.offset + sizeof(header);
    while (current < found.End())
    {
      const size_t want = (size_t)std::min((u64)buffersize, found.End() - current);
      if (!file.Read(current, buffer.get(), want))
        return false;

      md5.Update(buffer.get(), want);
      current += want;
    }
  }

  MD5Hash hash;
  md5.Final(hash.hash);
  return hash == header.hash;
}

bool PacketReader::Keep(const FoundPacket &found)
{
  if (found.state == FoundPacket::cancelled || IsCancelled())
  {
    offset = found.offset;
    read.ending = PacketsRead::cancelled;
    return false;
  }

  if (found.state == FoundPacket::invalid)
  {
    offset = found.offset + 1;
    return false;
  }

  LoadedPacket packet;
  if (Load(found, packet))
    read.packets.push_back(std::move(packet));

  offset = found.End();
  CountTo(offset);
  return true;
}

bool PacketReader::Load(const FoundPacket &found, LoadedPacket &packet)
{
  PACKET_HEADER header = found.header;

  packet.setid = header.setid;

  if (recoveryblockpacket_type == header.type)
  {
    packet.recovery.reset(new RecoveryPacket);
    return packet.recovery->Load(&file, found.offset, header);
  }
  else if (fileverificationpacket_type == header.type)
  {
    packet.verification.reset(new VerificationPacket);
    return packet.verification->Load(&file, found.offset, header);
  }
  else if (filedescriptionpacket_type == header.type)
  {
    packet.description.reset(new DescriptionPacket);
    return packet.description->Load(&file, found.offset, header);
  }
  else if (mainpacket_type == header.type)
  {
    packet.main.reset(new MainPacket);
    return packet.main->Load(&file, found.offset, header);
  }
  else if (creatorpacket_type == header.type)
  {
    packet.creator.reset(new CreatorPacket);
    return packet.creator->Load(&file, found.offset, header);
  }
  else if (unicodefilenamepacket_type == header.type)
  {
    packet.unicodename.reset(new UnicodeFilenamePacket);
    return packet.unicodename->Load(&file, found.offset, header);
  }

  return false;
}

void PacketReader::CountTo(u64 reached)
{
  if (reached > counted)
  {
    settings.progress.Add(reached - counted);
    counted = reached;
  }
}

} // namespace

PacketsRead ReadPackets(DiskFile &file, const PacketReadSettings &settings)
{
  return PacketReader(file, settings).Read();
}

} // namespace par2
