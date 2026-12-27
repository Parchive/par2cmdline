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
#include "containerlimits.h"

namespace par2
{

// The lower of two limits, where one which is not above zero is no limit
static u64 LowerLimit(const u64 limit, const i64 other)
{
  if (other <= 0)
    return limit;

  return limit == 0 ? (u64)other : std::min(limit, (u64)other);
}

// The directories whose limits apply to this process for a controller, which
// are those of its cgroup and of every one above it. In a container the path of
// the cgroup may be the one it has outside, where only the last of them exists.
static std::vector<std::string> CgroupDirectories(const std::string &controller, const FileReader &read)
{
  std::vector<std::string> directories;

  // Each line is hierarchy:controllers:path, with no controllers in version 2
  std::istringstream lines(read("/proc/self/cgroup"));
  std::string line;
  while (std::getline(lines, line))
  {
    const size_t names = line.find(':') + 1;
    const size_t end = line.find(":/", names);
    if (names == 0 || end == std::string::npos)
      continue;

    std::string root = "/sys/fs/cgroup";
    if (end != names)
    {
      if (("," + line.substr(names, end - names) + ",").find("," + controller + ",") == std::string::npos)
        continue;
      root += "/" + controller;
    }

    for (std::string path = line.substr(end + 1); path.size() > 1; path.erase(path.rfind('/')))
      directories.push_back(root + path);
    directories.push_back(root);
  }

  return directories;
}

u64 LimitMemory(const u64 memory, const FileReader &read)
{
  u64 limit = memory;

  std::istringstream meminfo(read("/proc/meminfo"));
  std::string label;
  i64 kilobytes = 0;
  if (meminfo >> label >> kilobytes && label == "MemTotal:")
    limit = LowerLimit(limit, kilobytes * 1024);

  for (const std::string &directory : CgroupDirectories("memory", read))
  {
    for (const char *name : {"/memory.high", "/memory.max", "/memory.limit_in_bytes"})
    {
      std::istringstream text(read(directory + name));
      i64 bytes = 0;
      if (text >> bytes)
        limit = LowerLimit(limit, bytes);
    }
  }

  return limit;
}

u32 LimitCpus(const u32 cpus, const FileReader &read)
{
  u64 limit = cpus;

  for (const std::string &directory : CgroupDirectories("cpu", read))
  {
    // Version 2 has the quota and the period in one file, version 1 in two
    std::istringstream text(read(directory + "/cpu.max")
                            + read(directory + "/cpu.cfs_quota_us")
                            + read(directory + "/cpu.cfs_period_us"));
    i64 quota = 0;
    i64 period = 0;
    if (text >> quota >> period && quota > 0 && period > 0)
      limit = LowerLimit(limit, (quota - 1) / period + 1);
  }

  return (u32)std::min<u64>(limit, std::numeric_limits<u32>::max());
}

} // namespace par2
