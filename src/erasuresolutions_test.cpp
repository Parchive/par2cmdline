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


// Asking twice for the same erased set solves it once
int test1() {
  CountingProcessor processor;
  ErasureSolutions solutions;
  ErrorLog errorlog;

  const std::vector<bool> present = {true, false, true, false};
  const std::vector<u16> available = {0, 1, 2};

  const ErasureSolution *first = 0;
  const ErasureSolution *second = 0;
  if (solutions.Solve(present, available, &processor, 0, vbNone, errorlog, first) != eSuccess
      || solutions.Solve(present, available, &processor, 0, vbNone, errorlog, second) != eSuccess)
  {
    std::cerr << "test1: the erasure could not be solved" << std::endl;
    return 1;
  }

  if (processor.offers != 1)
  {
    std::cerr << "test1: the processor was offered the erasure " << processor.offers << " times" << std::endl;
    return 1;
  }

  if (first != second)
  {
    std::cerr << "test1: the same erased set was solved twice" << std::endl;
    return 1;
  }

  if (first->ownfactors || first->exponents != std::vector<u16>({0, 1}))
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

  const ErasureSolution *one = 0;
  const ErasureSolution *two = 0;
  if (solutions.Solve({false, true, true, true}, available, &processor, 0, vbNone, errorlog, one) != eSuccess
      || solutions.Solve({true, false, false, true}, available, &processor, 0, vbNone, errorlog, two) != eSuccess)
  {
    std::cerr << "test2: the erasures could not be solved" << std::endl;
    return 1;
  }

  if (processor.offers != 2 || one == two)
  {
    std::cerr << "test2: two erased sets were solved " << processor.offers << " times" << std::endl;
    return 1;
  }

  if (one->exponents.size() != 1 || two->exponents.size() != 2)
  {
    std::cerr << "test2: the solutions use " << one->exponents.size() << " and "
              << two->exponents.size() << " recovery blocks" << std::endl;
    return 1;
  }

  // With source block 0 missing and only exponent 0 used, its coefficient
  // against every present block is 1, since every row of exponent 0 is ones
  for (u32 input = 0; input < 4; input++)
  {
    if (one->rs.GetFactor(input, 0) != 1)
    {
      std::cerr << "test2: coefficient " << input << " is " << one->rs.GetFactor(input, 0) << std::endl;
      return 1;
    }
  }

  return 0;
}


// The exponents a processor chose for itself are kept for the erased set
int test3() {
  CountingProcessor processor(true);
  ErasureSolutions solutions;
  ErrorLog errorlog;

  const std::vector<bool> present = {true, false, true};
  const std::vector<u16> available = {0, 3, 7};

  const ErasureSolution *first = 0;
  const ErasureSolution *second = 0;
  if (solutions.Solve(present, available, &processor, 0, vbNone, errorlog, first) != eSuccess
      || solutions.Solve(present, available, &processor, 0, vbNone, errorlog, second) != eSuccess)
  {
    std::cerr << "test3: the erasure could not be solved" << std::endl;
    return 1;
  }

  if (processor.offers != 1 || first != second)
  {
    std::cerr << "test3: the processor was offered the erasure " << processor.offers << " times" << std::endl;
    return 1;
  }

  if (!first->ownfactors || first->exponents != std::vector<u16>({7}))
  {
    std::cerr << "test3: the exponents the processor chose were not kept" << std::endl;
    return 1;
  }

  return 0;
}


// Too few recovery blocks is a repair that is not possible, and nothing is kept
int test4() {
  CountingProcessor processor;
  ErasureSolutions solutions;
  ErrorLog errorlog;

  const std::vector<bool> present = {false, false, true};
  const std::vector<u16> available = {0};

  const ErasureSolution *solution = 0;
  for (int attempt = 0; attempt < 2; attempt++)
  {
    if (solutions.Solve(present, available, &processor, 0, vbNone, errorlog, solution) != eRepairNotPossible
        || solution != 0)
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

// A set solved with no processor is offered to none, and the processor given
// it afterwards is offered it and, declining, has the matrix already solved
int test5() {
  CountingProcessor processor;
  ErasureSolutions solutions;
  ErrorLog errorlog;

  const std::vector<bool> present = {true, false, true, false};
  const std::vector<u16> available = {0, 1, 2};

  const ErasureSolution *checked = 0;
  const ErasureSolution *offered = 0;
  if (solutions.Solve(present, available, 0, 0, vbNone, errorlog, checked) != eSuccess
      || solutions.Solve(present, available, &processor, 0, vbNone, errorlog, offered) != eSuccess)
  {
    std::cerr << "test5: the erasure could not be solved" << std::endl;
    return 1;
  }

  if (processor.offers != 1 || checked != offered)
  {
    std::cerr << "test5: the processor was offered the erasure " << processor.offers << " times" << std::endl;
    return 1;
  }

  if (offered->ownfactors || offered->exponents != std::vector<u16>({0, 1}))
  {
    std::cerr << "test5: the matrix did not use the two lowest recovery blocks" << std::endl;
    return 1;
  }

  return 0;
}


// A new processor is offered a set the last one took for itself, and is given
// the matrix when it declines
int test6() {
  CountingProcessor taker(true);
  CountingProcessor decliner;
  ErasureSolutions solutions;
  ErrorLog errorlog;

  const std::vector<bool> present = {true, false, true};
  const std::vector<u16> available = {0, 3, 7};

  const ErasureSolution *taken = 0;
  if (solutions.Solve(present, available, &taker, 0, vbNone, errorlog, taken) != eSuccess
      || !taken->ownfactors || taken->exponents != std::vector<u16>({7}))
  {
    std::cerr << "test6: the first processor did not take the erasure" << std::endl;
    return 1;
  }

  solutions.ForgetOffers();

  const ErasureSolution *declined = 0;
  if (solutions.Solve(present, available, &decliner, 0, vbNone, errorlog, declined) != eSuccess)
  {
    std::cerr << "test6: the erasure could not be solved for the second processor" << std::endl;
    return 1;
  }

  if (decliner.offers != 1 || declined->ownfactors || declined->exponents != std::vector<u16>({0}))
  {
    std::cerr << "test6: the second processor was not given the matrix" << std::endl;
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
  if (test5()) {
    std::cerr << "FAILED: test5" << std::endl;
    return 1;
  }
  if (test6()) {
    std::cerr << "FAILED: test6" << std::endl;
    return 1;
  }

  std::cout << "SUCCESS: erasuresolutions_test complete." << std::endl;

  return 0;
}
