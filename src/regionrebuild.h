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

#ifndef __REGIONREBUILD_H__
#define __REGIONREBUILD_H__

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <vector>

#include <par2/backends.h>
#include <par2/libpar2.h>

#include "damageplan.h"

namespace par2
{

class DataBlock;
class DiskFile;
class ErrorLog;

// What a region rebuild works with
struct RegionRebuildSettings
{
  // Builds a processor for each region, or empty for the reference processor
  const std::function<std::unique_ptr<Processor>(const ProcessorConfig &)> &processor;

  u32                      threads;      // Shared among the processors
  size_t                   memorylimit;  // The most output the processors hold together
  Par2Observer            *observer;     // Notified of progress, or 0
  Verbosity                verbosity;    // How much detail it is given
  const std::atomic<bool> &cancelled;    // Set from any thread to stop the work
  ErrorLog                &errorlog;     // Given the reason for a failure
};

// How far a region rebuild got
struct RegionRebuildOutcome
{
  // Whether it had started on the data, so that a target file may be partly
  // written
  bool writing = false;

  // The bytes written to each target file, once every block has been
  std::map<const DiskFile*, u64> byteswritten;
};

// Write every block a repair has to write, in one pass over the data. A region
// is a byte range within every block, over which the same source blocks are
// erased. A block which was found is copied to its target block, where that is
// set, and the blocks erased in a region are rebuilt there from the recovery
// blocks.
//
// regions are those PlanDamagedRegions cut the blocks into. sourceblocks and
// targetblocks hold an entry for each source block: a source block is set where
// the block was found, and a target block where it is to be written. A block
// not found is read from its target block in the regions it is not erased in.
// recoveryblocks is keyed by exponent.
//
// The files of the target blocks must be open for writing, and are left open.
// Any other file is opened to read it and closed again.
//
// Returns eRepairNotPossible, having written nothing, when the recovery blocks
// cannot rebuild a region, and eCancelled when stopped before every block had
// been written. The caller deals with files left partly written.
Result RebuildRegions(std::vector<DamageRegion>        regions,
                      u64                              blocksize,
                      std::vector<DataBlock>          &sourceblocks,
                      std::vector<DataBlock>          &targetblocks,
                      const std::map<u32, DataBlock*> &recoveryblocks,
                      const RegionRebuildSettings     &settings,
                      RegionRebuildOutcome            &outcome);

} // namespace par2

#endif // __REGIONREBUILD_H__
