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
#include "factoredprocessor.h"

namespace par2
{

#ifdef _MSC_VER
#ifdef _DEBUG
#undef THIS_FILE
static char THIS_FILE[]=__FILE__;
#define new DEBUG_NEW
#endif
#endif

FactoredProcessor::FactoredProcessor(Par2Observer                     *observer,
                                     Verbosity                         verbosity,
                                     ErrorLog                         &errorlog,
                                     std::shared_ptr<ErasureSolutions> solutions)
: observer(observer)
, verbosity(verbosity)
, errorlog(errorlog)
, outputcount(0)
, chunklength(0)
, inputs(0)
, submissions(0)
, reference(false)
, solutions(std::move(solutions))
, creatematrix()
, solved(false)
, matrix(0)
, factors()
, processor()
{
}

bool FactoredProcessor::Build(const std::function<std::unique_ptr<Processor>(const ProcessorConfig &)> &factory,
                              const ProcessorConfig &config,
                              size_t maxlength,
                              u32 _outputcount)
{
  outputcount = _outputcount;
  reference = !factory;

  processor = factory
    ? factory(config)
    : std::unique_ptr<Processor>(new ReferenceProcessor(solutions->Multiplier(), config.numthreads));

  if (!processor)
  {
    errorlog.Record(ecProcessorFailed, "The processor the application supplied built nothing");
    return false;
  }

  if (!processor->Init(maxlength, outputcount))
  {
    errorlog.Record(ecOutOfMemory, "The processor could not allocate its buffers");
    return false;
  }

  return true;
}

void FactoredProcessor::StartChunk(size_t length)
{
  chunklength = length;
  inputs = 0;
  submissions = 0;

  processor->SetChunkLength(length);
  processor->ResetOutput();
}

bool FactoredProcessor::SetRecoveryExponents(u32 inputcount, const std::vector<u16> &exponents)
{
  assert(exponents.size() == outputcount);

  if (processor->OfferRecoveryExponents(inputcount, exponents.data(), outputcount))
  {
    UseMatrix(0);
    return true;
  }

  if (!solved)
  {
    bool computed = creatematrix.SetInput(inputcount);
    for (u16 exponent : exponents)
      computed = computed && creatematrix.SetOutput(false, exponent);
    computed = computed && creatematrix.Compute(observer, verbosity);

    if (!computed)
    {
      errorlog.RecordIfNone(ecProcessorFailed, "Could not compute the Reed Solomon matrix");
      return false;
    }

    solved = true;
  }

  UseMatrix(&creatematrix);
  return true;
}

Result FactoredProcessor::SetErasures(const std::vector<bool> &present, std::vector<u16> &exponents)
{
  ErasureSolution solution;
  const Result result = solutions->Solve(present, exponents, *processor, observer, verbosity, errorlog, solution);
  if (result != eSuccess)
    return result;

  UseMatrix(solution.matrix);
  exponents = std::move(solution.exponents);
  return eSuccess;
}

void FactoredProcessor::UseMatrix(const ReedSolomon<Galois16> *_matrix)
{
  matrix = _matrix;
  if (matrix)
    factors.resize((size_t)outputcount * NUM_TRANSFER_BUFFERS);
}

size_t FactoredProcessor::SubmittedLength(u64 datalength) const
{
  return reference ? (size_t)std::min<u64>(chunklength, (datalength + 3) & ~(u64)3) : chunklength;
}

bool FactoredProcessor::SkipInput(u64 datalength)
{
  if (SubmittedLength(datalength) != 0)
    return false;

  inputs++;
  return true;
}

std::future<void> FactoredProcessor::AddInput(const void *data, u64 datalength)
{
  const u32 inputindex = inputs++;
  const u32 submission = submissions++;

  u16 *column = 0;
  if (matrix)
  {
    column = &factors[(size_t)(submission % NUM_TRANSFER_BUFFERS) * outputcount];
    for (u32 outputindex=0; outputindex<outputcount; outputindex++)
      column[outputindex] = matrix->GetFactor(inputindex, outputindex);
  }

  processor->WaitForAdd();
  return processor->AddInput(data, SubmittedLength(datalength), inputindex, column);
}

void FactoredProcessor::EndInput(void)
{
  processor->EndInput();
}

const void *FactoredProcessor::GetOutput(u32 index, void *buffer)
{
  if (const void *output = processor->PeekOutput(index))
    return output;

  return processor->GetOutput(index, buffer) ? buffer : 0;
}

} // namespace par2
