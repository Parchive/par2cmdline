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

#ifndef PAR2_BACKENDS_H
#define PAR2_BACKENDS_H

#include <cstddef>
#include <functional>
#include <memory>

#include <par2/processor.h>
#include <par2/hasher.h>
#include <par2/md5stream.h>
#include <par2/storage.h>
#include <par2/types.h>

namespace par2
{

// The budgets a backend is built with. What it accumulates is given separately,
// by Processor::Init, once the number of recovery blocks is known.
struct ProcessorConfig
{
  u32    numthreads;   // The thread budget, from -t
  size_t memorylimit;  // The memory budget, from -m
};

// What a hasher is built with. Empty for now, and here so that it can gain a
// field without every factory changing shape. It carries no thread budget,
// because one instance belongs to one thread at a time and the caller keeps
// the threading.
struct HasherConfig
{
};

// The implementations an application supplies. A factory left empty selects the
// one built into par2cmdline, as does an md5stream factory which returns none.
// Where the library was built without that one, what needs it fails with
// ecBackendMissing. A library built without its own processor has no matrix
// either, so a Processor has to take what it is offered.
// The factories may be called from several threads at once. A storage left
// empty keeps every data file on disk; Par2Creator and PAR1 sets ignore it.
struct Backends
{
  std::function<std::unique_ptr<Processor>(const ProcessorConfig &)> processor;
  std::function<std::unique_ptr<Hasher>(const HasherConfig &)>       hasher;
  std::function<std::unique_ptr<MD5Stream>(void)>                    md5stream;
  std::shared_ptr<Storage>                                           storage;
};

} // namespace par2

#endif // PAR2_BACKENDS_H
