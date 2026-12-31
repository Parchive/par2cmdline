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

#include "libpar2internal.h"
#include "erasuresolutions.h"

using namespace par2;


// Counts the erasures it is offered, and takes them only when told to
class CountingProcessor : public Processor
{
public:
  explicit CountingProcessor(bool solves = false) : solves(solves), offers(0) {}

  bool Init(size_t, u32) override {return true;}
  void SetChunkLength(size_t) override {}
  void ResetOutput(void) override {}
  void WaitForAdd(void) override {}
  std::future<void> AddInput(const void *, size_t, u32, const u16 *) override
  {
    std::promise<void> done;
    done.set_value();
    return done.get_future();
  }
  void EndInput(void) override {}
  bool GetOutput(u32, void *) override {return false;}

  bool OfferErasures(const std::vector<bool> &present, std::vector<u16> &exponents) override
  {
    offers++;
    if (!solves)
      return false;

    u32 missing = 0;
    for (bool found : present)
      missing += found ? 0 : 1;

    // Choose the highest exponents, which the matrix would not
    exponents.erase(exponents.begin(), exponents.end() - missing);
    return true;
  }

  bool solves;
  u32  offers;
};


// Every processor is offered an erased set, and those which decline it share one
// matrix
int test1() {
  CountingProcessor processor;
  CountingProcessor another;
  ErasureSolutions solutions;
  ErrorLog errorlog;

  const std::vector<bool> present = {true, false, true, false};
  const std::vector<u16> available = {0, 1, 2};

  ErasureSolution first;
  ErasureSolution second;
  if (solutions.Solve(present, available, processor, 0, vbNone, errorlog, first) != eSuccess
      || solutions.Solve(present, available, another, 0, vbNone, errorlog, second) != eSuccess)
  {
    std::cerr << "test1: the erasure could not be solved" << std::endl;
    return 1;
  }

  if (processor.offers != 1 || another.offers != 1)
  {
    std::cerr << "test1: the processors were offered the erasure " << processor.offers << " and "
              << another.offers << " times" << std::endl;
    return 1;
  }

  if (first.matrix == 0 || first.matrix != second.matrix)
  {
    std::cerr << "test1: the same erased set was solved twice" << std::endl;
    return 1;
  }

  if (first.exponents != std::vector<u16>({0, 1}) || second.exponents != first.exponents)
  {
    std::cerr << "test1: the matrix did not use the two lowest recovery blocks" << std::endl;
    return 1;
  }

  return 0;
}


// Each erased set is solved on its own
int test2() {
  CountingProcessor processor;
  ErasureSolutions solutions;
  ErrorLog errorlog;

  const std::vector<u16> available = {0, 1, 2};

  ErasureSolution one;
  ErasureSolution two;
  if (solutions.Solve({false, true, true, true}, available, processor, 0, vbNone, errorlog, one) != eSuccess
      || solutions.Solve({true, false, false, true}, available, processor, 0, vbNone, errorlog, two) != eSuccess)
  {
    std::cerr << "test2: the erasures could not be solved" << std::endl;
    return 1;
  }

  if (one.matrix == 0 || two.matrix == 0 || one.matrix == two.matrix)
  {
    std::cerr << "test2: two erased sets were not given a matrix each" << std::endl;
    return 1;
  }

  if (one.exponents.size() != 1 || two.exponents.size() != 2)
  {
    std::cerr << "test2: the solutions use " << one.exponents.size() << " and "
              << two.exponents.size() << " recovery blocks" << std::endl;
    return 1;
  }

  // With source block 0 missing and only exponent 0 used, its coefficient
  // against every present block is 1, since every row of exponent 0 is ones
  for (u32 input = 0; input < 4; input++)
  {
    u16 factor = 0;
    one.matrix->GetFactors(input, 1, &factor);
    if (factor != 1)
    {
      std::cerr << "test2: coefficient " << input << " is " << factor << std::endl;
      return 1;
    }
  }

  return 0;
}


// A processor which takes an erased set is given no matrix, and its choice of
// recovery blocks is kept. The next processor is still offered the set, and is
// given the matrix when it declines.
int test3() {
  CountingProcessor taker(true);
  CountingProcessor decliner;
  ErasureSolutions solutions;
  ErrorLog errorlog;

  const std::vector<bool> present = {true, false, true};
  const std::vector<u16> available = {0, 3, 7};

  ErasureSolution taken;
  ErasureSolution declined;
  if (solutions.Solve(present, available, taker, 0, vbNone, errorlog, taken) != eSuccess
      || solutions.Solve(present, available, decliner, 0, vbNone, errorlog, declined) != eSuccess)
  {
    std::cerr << "test3: the erasure could not be solved" << std::endl;
    return 1;
  }

  if (taken.matrix != 0 || taken.exponents != std::vector<u16>({7}))
  {
    std::cerr << "test3: the recovery blocks the processor chose were not kept" << std::endl;
    return 1;
  }

  if (decliner.offers != 1 || declined.matrix == 0 || declined.exponents != std::vector<u16>({0}))
  {
    std::cerr << "test3: the second processor was not given the matrix" << std::endl;
    return 1;
  }

  return 0;
}


// Too few recovery blocks is a repair that is not possible, however often it is
// asked for
int test4() {
  CountingProcessor processor;
  ErasureSolutions solutions;
  ErrorLog errorlog;

  const std::vector<bool> present = {false, false, true};
  const std::vector<u16> available = {0};

  for (int attempt = 0; attempt < 2; attempt++)
  {
    ErasureSolution solution;
    if (solutions.Solve(present, available, processor, 0, vbNone, errorlog, solution) != eRepairNotPossible
        || solution.matrix != 0 || !solution.exponents.empty())
    {
      std::cerr << "test4: two missing blocks were solved from one recovery block" << std::endl;
      return 1;
    }
  }

  Par2Error error;
  if (!errorlog.First(&error) || error.code != ecRecoveryUnsolvable)
  {
    std::cerr << "test4: the failure was not recorded as unsolvable" << std::endl;
    return 1;
  }

  return 0;
}


int main() {
  if (test1()) {
    std::cerr << "FAILED: test1" << std::endl;
    return 1;
  }
  if (test2()) {
    std::cerr << "FAILED: test2" << std::endl;
    return 1;
  }
  if (test3()) {
    std::cerr << "FAILED: test3" << std::endl;
    return 1;
  }
  if (test4()) {
    std::cerr << "FAILED: test4" << std::endl;
    return 1;
  }

  std::cout << "SUCCESS: erasuresolutions_test complete." << std::endl;

  return 0;
}
