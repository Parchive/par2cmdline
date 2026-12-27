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

#ifndef __PACKETREADER_H__
#define __PACKETREADER_H__

#include <atomic>
#include <memory>
#include <vector>

#include <par2/backends.h>

#include "progressmeter.h"

namespace par2
{

class DiskFile;
class TaskPool;

// A packet read from a PAR2 file. Only the member for its type is set.
struct LoadedPacket
{
  MD5Hash                                setid;
  std::unique_ptr<RecoveryPacket>        recovery;
  std::unique_ptr<VerificationPacket>    verification;
  std::unique_ptr<DescriptionPacket>     description;
  std::unique_ptr<MainPacket>            main;
  std::unique_ptr<CreatorPacket>         creator;
  std::unique_ptr<UnicodeFilenamePacket> unicodename;
};

// What reading one PAR2 file found
struct PacketsRead
{
  enum Ending
  {
    atend,      // Read to the end
    cancelled,  // Stopped before that by a cancel
    failed      // A read failed, so packets may be missing
  };

  std::vector<LoadedPacket> packets;   // In file order, whichever set they belong to
  Ending                    ending = atend;
};

// What the packets of a PAR2 file are read with
struct PacketReadSettings
{
  const Backends          &backends;   // Takes the hash of each packet
  TaskPool                *pool;       // Checks the hashes, or 0 to do so on the calling thread
  size_t                   budget;     // The most bytes of the file to hold in memory at once
  const std::atomic<bool> &cancelled;  // Set from any thread to stop the reading
  ProgressMeter<u64>      &progress;   // Counts the bytes read, and may be shared with other files
};

// Read the packets with a correct hash from an open PAR2 file, passing over
// anything else in it. Several files may be read at once, on the same pool.
//
// The file is left open. A recovery packet keeps a pointer to it, and has to
// have it open again to read its data.
PacketsRead ReadPackets(DiskFile &file, const PacketReadSettings &settings);

} // namespace par2

#endif // __PACKETREADER_H__
