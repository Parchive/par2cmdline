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
};

// Finds, checks and loads the packets of an opened PAR2 file, reading through
// buffer
struct PacketReader
{
  DiskFile *diskfile;
  u64       filesize;
  u8       *buffer;
  size_t    buffersize;

  // Find the next packet at or after offset whose header has the magic and a
  // usable length, false when there is none
  bool Find(u64 &offset, PACKET_HEADER &header) const;
  // Check a found packet's hash with md5, from data when it holds the whole
  // packet
  void Check(FoundPacket &found, const u8 *data, MD5Stream &md5) const;
  // Load a checked packet, false if it is not of a type the set uses
  bool Load(const FoundPacket &found, LoadedPacket &packet) const;
};

bool PacketReader::Find(u64 &offset, PACKET_HEADER &header) const
{
  // Continue as long as there is at least enough for the packet header
  while (offset + sizeof(PACKET_HEADER) <= filesize)
  {
    // Attempt to read the next packet header
    if (!diskfile->Read(offset, &header, sizeof(header)))
      return false;

    // Does this look like it might be a packet
    if (packet_magic != header.magic)
    {
      offset++;

      // Is there still enough for at least a whole packet header
      while (offset + sizeof(PACKET_HEADER) <= filesize)
      {
        // How much can we read into the buffer
        size_t want = (size_t)std::min((u64)buffersize, filesize-offset);

        // Fill the buffer
        if (!diskfile->Read(offset, buffer, want))
          return false;

        // Scan the buffer for the magic value
        u8 *current = buffer;
        u8 *limit = &buffer[want-sizeof(PACKET_HEADER)];
        while (current <= limit && packet_magic != ((PACKET_HEADER*)current)->magic)
        {
          current++;
        }

        // What file offset did we reach
        offset += current-buffer;

        // Did we find the magic
        if (current <= limit)
        {
          memcpy(&header, current, sizeof(header));
          break;
        }
      }

      // Did we reach the end of the file
      if (offset + sizeof(PACKET_HEADER) > filesize)
        return false;
    }

    // Check the packet length
    if (sizeof(PACKET_HEADER) > header.length || // packet length is too small
        0 != (header.length & 3) ||              // packet length is not a multiple of 4
        filesize - offset < header.length)       // packet would extend beyond the end of the file
    {
      offset++;
      continue;
    }

    return true;
  }

  return false;
}

void PacketReader::Check(FoundPacket &found, const u8 *data, MD5Stream &md5) const
{
  const u64 offset = found.offset;
  const PACKET_HEADER &header = found.header;

  // Compute the MD5 Hash of the packet
  md5.Reset();
  md5.Update(&header.setid, sizeof(header)-offsetof(PACKET_HEADER, setid));

  // How much more do I need to read to get the whole packet
  u64 current = offset+sizeof(PACKET_HEADER);
  u64 limit = offset+header.length;

  if (data)
  {
    md5.Update(data + sizeof(PACKET_HEADER), (size_t)(header.length - sizeof(PACKET_HEADER)));
    current = limit;
  }

  while (current < limit)
  {
    size_t want = (size_t)std::min((u64)buffersize, limit-current);

    if (!diskfile->Read(current, buffer, want))
      break;

    md5.Update(buffer, want);

    current += want;
  }

  // Did the whole packet get processed
  if (current<limit)
  {
    found.state = FoundPacket::invalid;
    return;
  }

  // Check the calculated packet hash against the value in the header
  MD5Hash hash;
  md5.Final(hash.hash);
  found.state = hash == header.hash ? FoundPacket::valid : FoundPacket::invalid;
}

bool PacketReader::Load(const FoundPacket &found, LoadedPacket &packet) const
{
  const u64 offset = found.offset;
  PACKET_HEADER header = found.header;

  packet.setid = header.setid;

  if (recoveryblockpacket_type == header.type)
  {
    packet.recovery.reset(new RecoveryPacket);
    return packet.recovery->Load(diskfile, offset, header);
  }
  else if (fileverificationpacket_type == header.type)
  {
    packet.verification.reset(new VerificationPacket);
    return packet.verification->Load(diskfile, offset, header);
  }
  else if (filedescriptionpacket_type == header.type)
  {
    packet.description.reset(new DescriptionPacket);
    return packet.description->Load(diskfile, offset, header);
  }
  else if (mainpacket_type == header.type)
  {
    packet.main.reset(new MainPacket);
    return packet.main->Load(diskfile, offset, header);
  }
  else if (creatorpacket_type == header.type)
  {
    packet.creator.reset(new CreatorPacket);
    return packet.creator->Load(diskfile, offset, header);
  }
  else if (unicodefilenamepacket_type == header.type)
  {
    packet.unicodename.reset(new UnicodeFilenamePacket);
    return packet.unicodename->Load(diskfile, offset, header);
  }

  return false;
}

} // namespace

// Packets are found a window at a time, each assumed to end where its header
// says, and a window is read in one go into at most budget bytes and checked
// on the pool. Packets are kept in file order up to the first that fails, and
// the search resumes one byte past it, reusing what was checked beyond it.
PacketsRead ReadPackets(DiskFile &file, const PacketReadSettings &settings)
{
  PacketsRead read;

  DiskFile *const diskfile = &file;
  const u64 filesize = file.FileSize();
  TaskPool *const pool = settings.pool;
  const size_t budget = settings.budget;
  ProgressMeter<u64> &progress = settings.progress;

  const auto IsCancelled = [&settings] {return settings.cancelled.load(std::memory_order_relaxed);};

  // Bytes counted towards progress
  u64 counted = 0;

  // Where the next packet is searched for from
  u64 offset = 0;

  if (filesize > 0)
  {
    // What the search reads through, at most a quarter of the budget
    const size_t buffersize = (size_t)std::min<u64>(filesize, std::min<u64>(1048576,
                                                    std::max<u64>(65536, budget / 4)));
    std::unique_ptr<u8[]> buffer(new u8[buffersize]);
    const PacketReader reader = {diskfile, filesize, buffer.get(), buffersize};

    const u64    windowbudget = budget > buffersize ? budget - buffersize : 0;
    const size_t windowpackets = pool ? PACKET_WINDOW_PACKETS : 1;
    const u64    threads = pool ? std::min<u64>(pool->ThreadCount(), PACKET_WINDOW_THREADS) : 0;

    std::unique_ptr<u8[]> windowdata;
    size_t windowcapacity = 0;
    u64    windowstart = 0;
    bool   inmemory = false;

    std::vector<FoundPacket> window;
    std::map<u64, FoundPacket> checked;

    // The packet that did not fit in the last window, found by searching from
    // followingfrom
    FoundPacket following;
    u64         followingfrom = 0;
    bool        hasfollowing = false;

    // The streams not in use, one taken for each packet checked
    std::vector<std::unique_ptr<MD5Stream> > streams;
    std::vector<MD5Stream*>                  idle;
    std::mutex                               idlemutex;

    auto check = [&](const size_t i)
    {
      FoundPacket &found = window[i];
      if (found.state != FoundPacket::unchecked)
        return;

      if (IsCancelled())
      {
        found.state = FoundPacket::cancelled;
        return;
      }

      MD5Stream *md5;
      {
        std::lock_guard<std::mutex> lock(idlemutex);

        if (idle.empty())
        {
          streams.push_back(NewMD5Stream(settings.backends));
          idle.push_back(streams.back().get());
        }

        md5 = idle.back();
        idle.pop_back();
      }

      reader.Check(found, inmemory ? &windowdata[(size_t)(found.offset - windowstart)] : 0, *md5);

      std::lock_guard<std::mutex> lock(idlemutex);
      idle.push_back(md5);
    };

    while (read.ending != PacketsRead::cancelled)
    {
      if (offset + sizeof(PACKET_HEADER) <= filesize && IsCancelled())
      {
        read.ending = PacketsRead::cancelled;
        break;
      }

      window.clear();

      const bool resume = hasfollowing && followingfrom == offset;
      hasfollowing = false;

      u64 next = offset;
      u64 windowbytes = 0;
      while (window.size() < windowpackets)
      {
        FoundPacket found;
        if (resume && window.empty())
        {
          found = std::move(following);
        }
        else
        {
          found.offset = next;
          if (!reader.Find(found.offset, found.header))
            break;
        }

        // Room for a few packets the size of the first for each thread
        if (window.empty())
        {
          windowbytes = std::min<u64>(windowbudget, std::max<u64>(PACKET_WINDOW_MIN_SLOT, found.header.length)
                                                    * threads * SCAN_BATCH_PER_THREAD);
        }
        else if (found.offset + found.header.length - window.front().offset > windowbytes)
        {
          following = std::move(found);
          followingfrom = next;
          hasfollowing = true;
          break;
        }

        const auto earlier = checked.find(found.offset);
        if (earlier != checked.end())
        {
          found = std::move(earlier->second);
          checked.erase(earlier);
        }

        next = found.offset + found.header.length;
        window.push_back(std::move(found));
      }

      if (window.empty())
        break;

      windowstart = window.front().offset;
      const u64 span = next - windowstart;

      inmemory = false;
      if (pool && span <= windowbytes)
      {
        if (windowcapacity < span)
        {
          windowdata.reset();
          windowdata.reset(new u8[(size_t)windowbytes]);
          windowcapacity = (size_t)windowbytes;
        }

        inmemory = diskfile->Read(windowstart, windowdata.get(), (size_t)span);
      }

      // A window not in memory is checked here, through buffer
      if (inmemory)
      {
        TaskPool::Batch batch;
        pool->Submit(batch, 0, window.size(), check);
        pool->Wait(batch);
      }
      else
      {
        for (size_t i = 0; i < window.size(); ++i)
          check(i);
      }

      size_t kept = 0;
      for (; kept < window.size(); ++kept)
      {
        FoundPacket &found = window[kept];

        if (found.state == FoundPacket::cancelled || IsCancelled())
        {
          offset = found.offset;
          read.ending = PacketsRead::cancelled;
          break;
        }

        if (found.state == FoundPacket::invalid)
        {
          offset = found.offset + 1;
          break;
        }

        LoadedPacket packet;
        if (reader.Load(found, packet))
          read.packets.push_back(std::move(packet));

        offset = found.offset + found.header.length;

        progress.Add(offset - counted);
        counted = offset;
      }

      for (size_t i = kept + 1; i < window.size(); ++i)
      {
        FoundPacket &found = window[i];
        if (found.state == FoundPacket::valid || found.state == FoundPacket::invalid)
          checked.emplace(found.offset, std::move(found));
      }
      checked.erase(checked.begin(), checked.lower_bound(offset));
    }

    const u64 reached = read.ending == PacketsRead::cancelled ? offset : filesize;
    if (reached > counted)
      progress.Add(reached - counted);
  }

  if (read.ending == PacketsRead::atend && diskfile->ReadFailed())
    read.ending = PacketsRead::failed;

  return read;
}

} // namespace par2
