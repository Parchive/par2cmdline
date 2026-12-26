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
#include "erasuresolutions.h"

namespace par2
{

Result ErasureSolutions::Solve(const std::vector<bool> &present,
                               const std::vector<u16>  &available,
                               Processor               &processor,
                               Par2Observer            *observer,
                               Verbosity                verbosity,
                               ErrorLog                &errorlog,
                               ErasureSolution         &solution)
{
  solution = ErasureSolution();

  const ReedSolomon<Galois16> *matrix = 0;

  // Offer the erasure pattern, so that an implementation able to solve it for
  // itself is not made to wait for the matrix to be inverted only to read
  // columns out of it
  std::vector<u16> exponents = available;
  if (!processor.OfferErasures(present, exponents))
  {
    const Result solved = Matrix(present, available, observer, verbosity, errorlog, matrix);
    if (solved != eSuccess)
      return solved;

    exponents = matrix->UsedExponents();
  }

  if (exponents.size() != (size_t)std::count(present.begin(), present.end(), false))
  {
    errorlog.Record(ecInternalError, "The Reed Solomon matrix did not use one recovery block for each missing block");
    return eLogicError;
  }

  solution.exponents = std::move(exponents);
  solution.matrix = matrix;
  return eSuccess;
}

Result ErasureSolutions::Matrix(const std::vector<bool>      &present,
                                const std::vector<u16>       &available,
                                Par2Observer                 *observer,
                                Verbosity                     verbosity,
                                ErrorLog                     &errorlog,
                                const ReedSolomon<Galois16> *&matrix)
{
  std::unique_ptr<ReedSolomon<Galois16> > &solved = matrices[present];

  if (!solved)
  {
    std::unique_ptr<ReedSolomon<Galois16> > rs(new ReedSolomon<Galois16>);

    // Set the number of source blocks and which of them are present
    if (!rs->SetInput(present))
    {
      errorlog.Record(ecInternalError, "Could not give the source blocks to the Reed Solomon matrix");
      return eLogicError;
    }

    // Every recovery block loaded is offered, those beyond the number missing
    // standing in for any which cannot rebuild what is missing
    for (u16 exponent : available)
    {
      if (!rs->SetOutput(true, exponent))
      {
        errorlog.Record(ecInternalError, "Could not give a recovery block to the Reed Solomon matrix");
        return eLogicError;
      }
    }

    if (!rs->Compute(observer, verbosity))
    {
      errorlog.Record(ecRecoveryUnsolvable, "The recovery blocks loaded cannot rebuild this combination of missing blocks");
      return eRepairNotPossible;
    }

    solved = std::move(rs);
  }

  matrix = solved.get();
  return eSuccess;
}

} // namespace par2
