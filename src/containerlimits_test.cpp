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
#include <map>
#include <string>

#include "libpar2internal.h"
#include "containerlimits.h"

using namespace par2;

// A machine with 64GB and 20 CPUs, limited by what is in the files
static int Expect(const char *name, const std::map<std::string, std::string> &files, u64 memory, u32 cpus) {
  const FileReader read = [&files](const std::string &path) {
    const auto file = files.find(path);
    return file != files.end() ? file->second : std::string();
  };

  const u64 actualmemory = LimitMemory((u64)64 << 30, read);
  const u32 actualcpus = LimitCpus(20, read);
  if (actualmemory == memory && actualcpus == cpus)
    return 0;

  std::cerr << name << ": expected " << memory << " bytes and " << cpus << " CPUs, got "
            << actualmemory << " and " << actualcpus << std::endl;
  return 1;
}

int main() {
  int failed = 0;

  failed |= Expect("no limits", {}, (u64)64 << 30, 20);

  // The container's limit is on a cgroup it cannot see
  failed |= Expect("LXC", {
    {"/proc/meminfo", "MemTotal:        8388608 kB\nMemFree:         8240544 kB\n"},
    {"/proc/self/cgroup", "0::/\n"},
    {"/sys/fs/cgroup/memory.max", "max\n"},
    {"/sys/fs/cgroup/cpu.max", "max 100000\n"},
  }, (u64)8 << 30, 20);

  // The lowest limit is not the one on the process's own cgroup
  failed |= Expect("version 2", {
    {"/proc/meminfo", "MemTotal:       67108864 kB\n"},
    {"/proc/self/cgroup", "0::/user.slice/par2.scope\n"},
    {"/sys/fs/cgroup/user.slice/par2.scope/memory.max", "4294967296\n"},
    {"/sys/fs/cgroup/user.slice/par2.scope/cpu.max", "max 100000\n"},
    {"/sys/fs/cgroup/user.slice/memory.max", "1073741824\n"},
    {"/sys/fs/cgroup/user.slice/cpu.max", "150000 100000\n"},
  }, (u64)1 << 30, 2);

  failed |= Expect("memory.high", {
    {"/proc/self/cgroup", "0::/\n"},
    {"/sys/fs/cgroup/memory.high", "1073741824\n"},
    {"/sys/fs/cgroup/memory.max", "2147483648\n"},
  }, (u64)1 << 30, 20);

  // The path is the one outside the container
  failed |= Expect("version 1", {
    {"/proc/self/cgroup", "4:memory:/docker/ab\n3:cpuacct,cpu:/docker/ab\n1:name=systemd:/other\n"},
    {"/sys/fs/cgroup/memory/other/memory.limit_in_bytes", "1048576\n"},
    {"/sys/fs/cgroup/memory/memory.limit_in_bytes", "536870912\n"},
    {"/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "300000\n"},
    {"/sys/fs/cgroup/cpu/cpu.cfs_period_us", "100000\n"},
  }, (u64)512 << 20, 3);

  failed |= Expect("version 1 with no limits", {
    {"/proc/self/cgroup", "4:memory:/\n3:cpu,cpuacct:/\n"},
    {"/sys/fs/cgroup/memory/memory.limit_in_bytes", "9223372036854771712\n"},
    {"/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "-1\n"},
    {"/sys/fs/cgroup/cpu/cpu.cfs_period_us", "100000\n"},
  }, (u64)64 << 30, 20);

  if (failed)
    return 1;

  std::cout << "SUCCESS: containerlimits_test complete." << std::endl;

  return 0;
}
