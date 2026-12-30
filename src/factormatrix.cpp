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
#include "factormatrix.h"

namespace par2
{

#ifdef _MSC_VER
#ifdef _DEBUG
#undef THIS_FILE
static char THIS_FILE[]=__FILE__;
#define new DEBUG_NEW
#endif
#endif

#ifndef PAR2_NO_REFERENCE_PROCESSOR

namespace
{

class ReedSolomonMatrix : public FactorMatrix
{
public:
  void GetFactors(u32 inputindex, u32 outputcount, u16 *factors) const override
  {
    for (u32 outputindex=0; outputindex<outputcount; outputindex++)
      factors[outputindex] = rs.GetFactor(inputindex, outputindex);
  }

  std::vector<u16> UsedExponents(void) const override {return rs.UsedExponents();}

  ReedSolomon<Galois16> rs;
};

} // namespace

std::unique_ptr<FactorMatrix> SolveRecoveryBlocks(u32                     inputcount,
                                                  const std::vector<u16> &exponents,
                                                  Par2Observer           *observer,
                                                  Verbosity               verbosity,
                                                  ErrorLog               &errorlog)
{
  std::unique_ptr<ReedSolomonMatrix> matrix(new ReedSolomonMatrix);

  bool computed = matrix->rs.SetInput(inputcount);
  for (u16 exponent : exponents)
    computed = computed && matrix->rs.SetOutput(false, exponent);
  computed = computed && matrix->rs.Compute(observer, verbosity);

  if (!computed)
  {
    errorlog.RecordIfNone(ecProcessorFailed, "Could not compute the Reed Solomon matrix");
    return nullptr;
  }

  return std::move(matrix);
}

Result SolveMissingBlocks(const std::vector<bool>       &present,
                          const std::vector<u16>        &available,
                          Par2Observer                  *observer,
                          Verbosity                      verbosity,
                          ErrorLog                      &errorlog,
                          std::unique_ptr<FactorMatrix> &matrix)
{
  std::unique_ptr<ReedSolomonMatrix> solved(new ReedSolomonMatrix);

  // Set the number of source blocks and which of them are present
  if (!solved->rs.SetInput(present))
  {
    errorlog.Record(ecInternalError, "Could not give the source blocks to the Reed Solomon matrix");
    return eLogicError;
  }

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

  if (!solved->rs.Compute(observer, verbosity))
  {
    errorlog.Record(ecRecoveryUnsolvable, "The recovery blocks loaded cannot rebuild this combination of missing blocks");
    return eRepairNotPossible;
  }

  matrix = std::move(solved);
  return eSuccess;
}

#else

std::unique_ptr<FactorMatrix> SolveRecoveryBlocks(u32, const std::vector<u16> &, Par2Observer *, Verbosity, ErrorLog &errorlog)
{
  errorlog.Record(ecProcessorFailed, "The processor declined the exponents, and the library was built without a matrix to give it factors");
  return nullptr;
}

Result SolveMissingBlocks(const std::vector<bool> &, const std::vector<u16> &, Par2Observer *, Verbosity, ErrorLog &errorlog,
                          std::unique_ptr<FactorMatrix> &)
{
  errorlog.Record(ecRecoveryUnsolvable, "The processor declined this combination of missing blocks, and the library was built without a matrix to solve it");
  return eRepairNotPossible;
}

#endif

} // namespace par2
