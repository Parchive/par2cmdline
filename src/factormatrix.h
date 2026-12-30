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

#ifndef __FACTORMATRIX_H__
#define __FACTORMATRIX_H__

#include <memory>
#include <vector>

#include <par2/libpar2.h>

#include "errorlog.h"

namespace par2
{

// A solved Reed Solomon matrix, which gives the factors for a processor that
// does not work them out for itself
class FactorMatrix
{
public:
  virtual ~FactorMatrix(void) {}

  // The factors an input block is multiplied by for each of the first
  // outputcount output blocks
  virtual void GetFactors(u32 inputindex, u32 outputcount, u16 *factors) const = 0;

  // The exponents of the recovery blocks a repair reads, in the order they are
  // submitted
  virtual std::vector<u16> UsedExponents(void) const = 0;
};

// Solve the matrix which makes the recovery blocks with these exponents from
// inputcount source blocks. Null, with the reason recorded, when it cannot be.
std::unique_ptr<FactorMatrix> SolveRecoveryBlocks(u32                     inputcount,
                                                  const std::vector<u16> &exponents,
                                                  Par2Observer           *observer,
                                                  Verbosity               verbosity,
                                                  ErrorLog               &errorlog);

// Solve the matrix which rebuilds the source blocks present marks missing from
// the recovery blocks with the exponents in available, lowest first
Result SolveMissingBlocks(const std::vector<bool>       &present,
                          const std::vector<u16>        &available,
                          Par2Observer                  *observer,
                          Verbosity                      verbosity,
                          ErrorLog                      &errorlog,
                          std::unique_ptr<FactorMatrix> &matrix);

} // namespace par2

#endif // __FACTORMATRIX_H__
