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

#ifndef __ERASURESOLUTIONS_H__
#define __ERASURESOLUTIONS_H__

#include <map>
#include <memory>
#include <vector>

#include <par2/processor.h>

#include "errorlog.h"
#include "galois.h"
#include "reedsolomon.h"

namespace par2
{

// How one set of missing source blocks is rebuilt
struct ErasureSolution
{
  // The recovery blocks read, one for each missing source block, in the order
  // they are submitted after the source blocks which were found
  std::vector<u16>      exponents;

  // Whether the processor works the coefficients out for itself, leaving rs
  // unsolved
  bool                  ownfactors = false;

  ReedSolomon<Galois16> rs;
};

// The solutions for every erased set a repair has asked for, each matrix
// solved at most once, and each set offered once to each processor.
class ErasureSolutions
{
public:
  // The solution for the source blocks present marks missing, from the
  // recovery blocks with the exponents in available, lowest first. The
  // erasure is offered to processor, when there is one and it has not been
  // offered it before.
  Result Solve(const std::vector<bool> &present,
               const std::vector<u16>  &available,
               Processor               *processor,
               Par2Observer            *observer,
               Verbosity                verbosity,
               ErrorLog                &errorlog,
               const ErasureSolution  *&solution);

  // Forget which sets were offered, keeping the matrices solved
  void ForgetOffers(void);

  void Clear(void) {solutions.clear();}

private:
  struct Entry
  {
    std::unique_ptr<ErasureSolution> solution;
    bool                             offered = false;
    bool                             solved = false;
  };

  std::map<std::vector<bool>, Entry> solutions;
};

} // namespace par2

#endif // __ERASURESOLUTIONS_H__
