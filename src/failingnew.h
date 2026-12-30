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

#ifndef __FAILINGNEW_H__
#define __FAILINGNEW_H__

#include <atomic>
#include <cstdlib>
#include <new>

// Replaces the operator new of the test which includes this with one a test can
// make fail, or count the allocations of one size from

// How many more allocations succeed before one fails, or negative for all
static std::atomic<int> allocationsleft(-1);

// The size of the allocations to count, or zero for none
static std::atomic<std::size_t> countedsize(0);

// How many there have been
static std::atomic<unsigned int> countedallocations(0);

static void *Allocate(const std::size_t size)
{
  if (size != 0 && size == countedsize.load())
    ++countedallocations;

  if (allocationsleft.load() >= 0 && allocationsleft.fetch_sub(1) == 0)
    return 0;

  return std::malloc(size != 0 ? size : 1);
}

// Keeps a function from being inlined
#ifdef __GNUC__
# define PAR2_NOINLINE __attribute__((noinline))
#else
# define PAR2_NOINLINE
#endif

PAR2_NOINLINE void *operator new(std::size_t size)
{
  if (void *allocated = Allocate(size))
    return allocated;
  throw std::bad_alloc();
}

PAR2_NOINLINE void *operator new(std::size_t size, const std::nothrow_t &) noexcept {return Allocate(size);}
PAR2_NOINLINE void operator delete(void *allocated) noexcept {std::free(allocated);}
PAR2_NOINLINE void operator delete(void *allocated, std::size_t) noexcept {std::free(allocated);}
PAR2_NOINLINE void operator delete(void *allocated, const std::nothrow_t &) noexcept {std::free(allocated);}

#endif // __FAILINGNEW_H__
