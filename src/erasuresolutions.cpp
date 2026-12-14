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
                               const ErasureSolution  *&solution)
{
  auto found = solutions.find(present);
  if (found != solutions.end())
  {
    solution = found->second.get();
    return eSuccess;
  }

  solution = 0;

  std::unique_ptr<ErasureSolution> solved(new ErasureSolution);

  // Set the number of source blocks and which of them are present
  if (!solved->rs.SetInput(present))
  {
    errorlog.Record(ecInternalError, "Could not give the source blocks to the Reed Solomon matrix");
    return eLogicError;
  }

  u32 missing = 0;
  for (bool here : present)
    missing += here ? 0 : 1;

  if (missing > 0)
  {
    // Every recovery block loaded is offered, those beyond the number missing
    // standing in for any which cannot rebuild what is missing
    for (u16 exponent : available)
    {
      if (!solved->rs.SetOutput(true, exponent))
      {
        errorlog.Record(ecInternalError, "Could not give a recovery block to the Reed Solomon matrix");
        return eLogicError;
      }
    }

    // Offer the erasure pattern, so that an implementation able to solve it for
    // itself is not made to wait for the matrix to be inverted only to read
    // columns out of it
    solved->exponents = available;
    solved->ownfactors = processor.OfferErasures(present, solved->exponents);

    if (!solved->ownfactors)
    {
      if (!solved->rs.Compute(observer, verbosity))
      {
        errorlog.Record(ecRecoveryUnsolvable, "The recovery blocks loaded cannot rebuild this combination of missing blocks");
        return eRepairNotPossible;
      }

      solved->exponents = solved->rs.UsedExponents();
    }

    if (solved->exponents.size() != missing)
    {
      errorlog.Record(ecInternalError, "The Reed Solomon matrix did not use one recovery block for each missing block");
      return eLogicError;
    }
  }

  solution = solved.get();
  solutions[present] = std::move(solved);
  return eSuccess;
}

} // namespace par2
