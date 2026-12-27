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


#include <iostream>
#include <fstream>
#include <string>
#include <vector>

#include "libpar2internal.h"
#include "packetreader.h"

using namespace par2;


static const char *const FILENAME = "packetreader_test.par2";
static const size_t RECOVERYSIZE = sizeof(PACKET_HEADER) + 1000;

// A packet of the set with this number, whose header says it is longer than it
// is by extra
static std::string Packet(const PACKETTYPE &type, const std::string &body, u8 set = 1, u64 extra = 0)
{
  PACKET_HEADER header;
  header.magic = packet_magic;
  header.length = sizeof(header) + body.size() + extra;
  header.type = type;
  memset(header.setid.hash, set, sizeof(header.setid.hash));

  MD5Context context;
  context.Update(&header.setid, sizeof(header) - offsetof(PACKET_HEADER, setid));
  context.Update(body.data(), body.size());
  context.Final(header.hash);

  return std::string((const char*)&header, sizeof(header)) + body;
}

static std::string Recovery(u8 exponent, u64 extra = 0)
{
  std::string body(RECOVERYSIZE - sizeof(PACKET_HEADER), 0);
  for (size_t i = 4; i < body.size(); ++i)
    body[i] = (char)(i * 31 + i / 256 + exponent);
  body[0] = (char)exponent;

  return Packet(recoveryblockpacket_type, body, 1, extra);
}

// Read the packets of a file which holds this, giving the set and the exponent
// or type of each and how it ended, on a pool or none. The file is opened as
// one which is longer than it is by missing.
static std::string Read(const std::string &contents, TaskPool *pool, size_t budget, size_t missing = 0)
{
  std::ofstream(FILENAME, std::ofstream::out | std::ofstream::binary) << contents;

  DiskFile file;
  if (!file.Open(FILENAME, contents.size() + missing))
    return "not opened";

  const Backends backends;
  const std::atomic<bool> cancelled(false);
  ProgressMeter<u64> progress(contents.size(), phLoading);
  const PacketsRead read = ReadPackets(file, {backends, pool, budget, cancelled, progress});

  std::string found;
  for (const LoadedPacket &packet : read.packets)
  {
    found += std::to_string(packet.setid.hash[0]) + ":";
    found += packet.recovery ? std::to_string(packet.recovery->Exponent()) : packet.creator ? "creator" : "other";
    found += " ";
  }

  static const char *const endings[] = {"end", "cancelled", "failed"};
  return found + endings[read.ending] + (file.IsOpen() ? "" : ", closed");
}

// How much of a file of this size to hold in memory: all of it, a few packets
// at once, and none
static std::vector<size_t> Budgets(size_t size)
{
  return {size + 8 * 1048576, size + 2500, 0};
}

// Damaged packets are passed over and those around them kept, whichever set
// they belong to, however they are checked
int test1()
{
  std::string changed = Recovery(1);
  changed[500] ^= 1;

  // A header inside the body of a good packet
  std::string body = Recovery(6).substr(sizeof(PACKET_HEADER));
  body.replace(200, sizeof(PACKET_HEADER), Packet(creatorpacket_type, ""));

  // Lengths which are too short, not a multiple of 4, or would end a packet past
  // the largest offset there is
  const std::string lengths = Packet(creatorpacket_type, "", 1, ~(u64)3) + Packet(creatorpacket_type, "uneven");
  const u64 wraps = ~(u64)3 - sizeof(PACKET_HEADER);
  std::string wrapped = Packet(creatorpacket_type, "", 1, wraps);
  wrapped[20] ^= 1;

  const std::string contents = Recovery(0) + changed + Recovery(2) + Recovery(3, RECOVERYSIZE) + Recovery(4)
                               + Recovery(5) + Packet(recoveryblockpacket_type, body) + "garbage" + lengths
                               + Packet(creatorpacket_type, "test", 2) + Recovery(7) + wrapped + Recovery(8)
                               + Packet(creatorpacket_type, "", 1, wraps) + Recovery(9) + Recovery(10).substr(0, 900);
  const std::string expected = "1:0 1:2 1:4 1:5 1:6 2:creator 1:7 1:8 1:9 end";

  TaskPool pool(4);
  for (TaskPool *checking : {(TaskPool*)0, &pool})
  {
    for (size_t budget : Budgets(contents.size()))
    {
      const std::string found = Read(contents, checking, budget);
      if (found != expected)
      {
        std::cerr << "test1: " << (checking ? "a pool" : "one thread") << " with " << budget
                  << " bytes found " << found << std::endl;
        return 1;
      }
    }
  }

  return 0;
}

// Files damaged in many ways hold the same packets however they are checked
int test2()
{
  std::string whole;
  for (u8 exponent = 0; exponent < 12; ++exponent)
    whole += Recovery(exponent);

  u32 state = 1;
  auto random = [&state](size_t limit) {
    state = state * 1664525u + 1013904223u;
    return (size_t)(state >> 8) % limit;
  };

  TaskPool pool(4);
  for (int round = 0; round < 300; ++round)
  {
    std::string damaged = whole;
    for (size_t changes = 1 + random(4); changes > 0; --changes)
    {
      const size_t at = random(damaged.size() - 200);
      const size_t packet = damaged.find("PAR2", at);

      switch (random(5))
      {
        case 0: damaged[at] ^= (char)(1 + random(255)); break;
        case 1: damaged.erase(at, 1 + random(1500)); break;
        case 2: damaged.insert(at, random(1500), 'x'); break;
        case 3: damaged.insert(at, Recovery(20).substr(0, 1 + random(RECOVERYSIZE))); break;
        case 4:
          if (packet != std::string::npos && packet + 16 < damaged.size())
            damaged[packet + 8 + random(8)] ^= (char)(1 + random(255));
          break;
      }
    }

    const std::string expected = Read(damaged, 0, 0);
    for (size_t budget : Budgets(damaged.size()))
    {
      const std::string found = Read(damaged, &pool, budget);
      if (found != expected)
      {
        std::cerr << "test2: in round " << round << " a pool with " << budget << " bytes found "
                  << found << ", and one thread " << expected << std::endl;
        return 1;
      }
    }
  }

  return 0;
}

// Reading stops when it is cancelled, keeping what was found, and reports the
// whole of a file which is read to its end
int test3()
{
  class Observer : public Par2Observer
  {
  public:
    void OnProgress(Phase, u32 permille) override {last = permille; cancelled = cancels;}

    bool cancels = false;
    std::atomic<bool> cancelled{false};
    u32 last = 0;
  };

  const std::string contents = Recovery(0) + Recovery(1) + Recovery(2) + "garbage";
  std::ofstream(FILENAME, std::ofstream::out | std::ofstream::binary) << contents;

  for (bool cancels : {false, true})
  {
    Observer observer;
    observer.cancels = cancels;

    DiskFile file;
    file.Open(FILENAME);
    const Backends backends;
    ProgressMeter<u64> progress(contents.size(), phLoading, &observer);
    const PacketsRead read = ReadPackets(file, {backends, 0, 0, observer.cancelled, progress});

    if (read.packets.size() != (cancels ? 1 : 3) || (observer.last == 1000) == cancels
        || read.ending != (cancels ? PacketsRead::cancelled : PacketsRead::atend))
    {
      std::cerr << "test3: " << (cancels ? "a cancelled read" : "a whole read") << " found " << read.packets.size()
                << " packets, ended with " << read.ending << " and reported " << observer.last << std::endl;
      return 1;
    }
  }

  return 0;
}

// The packets before the place a file cannot be read past are kept, and the
// reading does not count as having reached the end
int test4()
{
  const std::string whole = Recovery(0) + Recovery(1) + Recovery(2) + Recovery(3);

  TaskPool pool(4);
  for (TaskPool *checking : {(TaskPool*)0, &pool})
  {
    // Between two packets, in a header and in a body
    for (size_t extra : {(size_t)0, (size_t)20, (size_t)500})
    {
      const size_t size = 2 * RECOVERYSIZE + extra;
      for (size_t budget : Budgets(whole.size()))
      {
        const std::string found = Read(whole.substr(0, size), checking, budget, whole.size() - size);
        if (found != "1:0 1:1 failed")
        {
          std::cerr << "test4: " << (checking ? "a pool" : "one thread") << " with " << budget
                    << " bytes and " << size << " which can be read found " << found << std::endl;
          return 1;
        }
      }
    }
  }

  return 0;
}

int main()
{
  int failed = 0;
  if (test1())
  {
    std::cerr << "FAILED: test1" << std::endl;
    failed = 1;
  }
  if (test2())
  {
    std::cerr << "FAILED: test2" << std::endl;
    failed = 1;
  }
  if (test3())
  {
    std::cerr << "FAILED: test3" << std::endl;
    failed = 1;
  }
  if (test4())
  {
    std::cerr << "FAILED: test4" << std::endl;
    failed = 1;
  }

  remove(FILENAME);

  if (!failed)
    std::cout << "SUCCESS: packetreader_test complete." << std::endl;

  return failed;
}
