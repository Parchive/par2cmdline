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

#ifndef __CONTAINERLIMITS_H__
#define __CONTAINERLIMITS_H__

#include <functional>
#include <string>

#include <par2/types.h>

namespace par2
{

// Gives the contents of a file, or nothing when it cannot be read
typedef std::function<std::string(const std::string &path)> FileReader;

// What this process may use of the machine's memory in bytes, going by
// /proc/meminfo and the limits of its cgroups. Zero is memory which could not
// be found.
u64 LimitMemory(const u64 memory, const FileReader &read);

// What this process may use of the machine's CPUs, going by the quotas of its
// cgroups. A part of a CPU counts as a whole one.
u32 LimitCpus(const u32 cpus, const FileReader &read);

} // namespace par2

#endif // __CONTAINERLIMITS_H__
