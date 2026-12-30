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

// How one processor rebuilds one set of missing source blocks
struct ErasureSolution
{
  // The recovery blocks read, one for each missing source block, in the order
  // they are submitted after the source blocks which were found
  std::vector<u16>             exponents;

  // The solved matrix, which the ErasureSolutions keeps, or null when the
  // processor works the coefficients out for itself
  const ReedSolomon<Galois16> *matrix = 0;
};

// What the processors of a region rebuild share: the matrix for each erased set,
// solved at most once, and the table the reference processor multiplies with
class ErasureSolutions
{
public:
  // Offer processor the source blocks present marks missing, of which there is
  // at least one, and the recovery blocks with the exponents in available,
  // lowest first. When it declines, solve the matrix unless an earlier call has.
  Result Solve(const std::vector<bool> &present,
               const std::vector<u16>  &available,
               Processor               &processor,
               Par2Observer            *observer,
               Verbosity                verbosity,
               ErrorLog                &errorlog,
               ErasureSolution         &solution);

  // For reference processors to multiply with. It holds no matrix.
  ReedSolomon<Galois16> &Multiplier(void) {return multiplier;}

private:
  // The matrix which rebuilds the source blocks present marks missing
  Result Matrix(const std::vector<bool>      &present,
                const std::vector<u16>       &available,
                Par2Observer                 *observer,
                Verbosity                     verbosity,
                ErrorLog                     &errorlog,
                const ReedSolomon<Galois16> *&matrix);

  std::map<std::vector<bool>, std::unique_ptr<ReedSolomon<Galois16> > > matrices;
  ReedSolomon<Galois16>                                                 multiplier;
};

} // namespace par2

#endif // __ERASURESOLUTIONS_H__
