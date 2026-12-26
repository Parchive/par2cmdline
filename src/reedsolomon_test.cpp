//  This file is part of par2cmdline (a PAR 2.0 compatible file verification and
//  repair tool). See http://parchive.sourceforge.net for details of PAR 2.0.
//
//  Copyright (c) 2019 Michael D. Nahas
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


#include <cstring>
#include <iostream>
#include <memory>
#include <stdlib.h>

#include "libpar2internal.h"
#include "reedsolomon.h"

using namespace par2;


/* trace from test11.log

Creator.SetInput 100
Creator.SetOutput 0 4
Creator.Compute
creator.process 10004 0 0
creator.process 10004 0 1
creator.process 10004 0 2
creator.process 10004 0 3
creator.process 10004 0 4
creator.process 10004 1 0
creator.process 10004 1 1
creator.process 10004 1 2
creator.process 10004 1 3
creator.process 10004 1 4
creator.process 10004 2 0
creator.process 10004 2 1
creator.process 10004 2 2
...
creator.process 10004 97 4
creator.process 10004 98 0
creator.process 10004 98 1
creator.process 10004 98 2
creator.process 10004 98 3
creator.process 10004 98 4
creator.process 10004 99 0
creator.process 10004 99 1
creator.process 10004 99 2
creator.process 10004 99 3
creator.process 10004 99 4
...
...
...
Repairer.SetInput 100 true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true false false false true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true true false true true true true true true true true true true false
Repair.SetOutput true 0
Repair.SetOutput true 1
Repair.SetOutput true 2
Repair.SetOutput true 3
Repair.SetOutput true 4
repair.compute
repair.process 10004 0 1
repair.process 10004 0 2
repair.process 10004 0 4
repair.process 10004 0 0
repair.process  10004 0 3

repair.process
repair.process 10004
repair.process 10004
repair.process  1  1
10004
repair.process 2
 1 3
10004
4
1 0
repair.process 10004 2 2
repair.process 10004 2 3
repair.process 10004 2
repair.process 10004 2 1
repair.process
*/


/* Reed-Solomon operations require a field.
   This is a dummy one, using a prime number.
   Due to how Log() is implemented, the prime must be greater than 3.
 */



/**  This is a simpler field than Galois.
 *   I'm not sure why ReedSolomon was
 *   specialized for Galois8 and Galois16.
 *   It should be made to work with this type.
 *
#include <cmath>

template <const unsigned int prime, typename valuetype, int bits>
class PrimeField
{
public:
  typedef valuetype ValueType;

  // Basic constructors
  PrimeField(void) { value = 0; }
  PrimeField(ValueType v) { value = v;}

  // Copy and assignment
  PrimeField(const PrimeField &right) {value = right.value;}
  PrimeField& operator = (const PrimeField &right) { value = right.value; return *this;}

  // Addition
  PrimeField operator + (const PrimeField &right) const { return (valuetype) ((value + (unsigned long) right.value) % prime); }
  PrimeField& operator += (const PrimeField &right) { value = (valuetype) ((value + (unsigned long) right.value) % prime); return *this;}

  // Subtraction
  PrimeField operator - (const PrimeField &right) const { return (right.value <= value) ? value - right.value : prime + value - right.value;}
  PrimeField& operator -= (const PrimeField &right) { value = (right.value <= value) ? value - right.value : prime + value - right.value; return *this;}

  // Multiplication
  PrimeField operator * (const PrimeField &right) const { return (valuetype) ((value * (unsigned long) right.value) % prime); }
  PrimeField& operator *= (const PrimeField &right) { value = (valuetype) ((value * (unsigned long) right.value) % prime); return *this;}

  // Division
  PrimeField operator / (const PrimeField &right) const { return (valuetype) ((value * (unsigned long) reciprocal(right.value)) % prime); }
  PrimeField& operator /= (const PrimeField &right) { value = (valuetype) ((value * (unsigned long) reciprocal(right.value)) % prime); return *this;}

  // Power
  PrimeField pow(unsigned int right) const { return (valuetype) (((long) std::pow((double) value, (double) right)) % prime); }
  PrimeField operator ^ (unsigned int right) const { return (valuetype) (((long) std::pow((double) value, (double) right)) % prime); }
  PrimeField& operator ^= (unsigned int right) { value = (valuetype) (((long) std::pow((double) value, (double) right)) % prime); return *this; }

  // Cast to value and value access
  operator ValueType(void) const {return value;}
  ValueType Value(void) const {return value;}

  // Direct log and antilog
  // base 2
  ValueType Log(void) const {
    ValueType v(1);
    for (int i = 0; i < prime; i++) {
      if (v == value)
	return i;
      v = (valuetype) ((2l*v)%prime);
    }
    std::cerr << "Did not find multiplicative inverse for " << value << std::endl;
  }
  ValueType ALog(void) const { return (valuetype) (((long) std::pow((double) 2, (double) value)) % prime); }

  enum
  {
    Bits  = bits,
    //    Count = GaloisTable<bits,generator,valuetype>::Count,
    //    Limit = GaloisTable<bits,generator,valuetype>::Limit,
  };

protected:
  ValueType reciprocal(ValueType v) {
    if (v == 0)
      return v;
    for (ValueType i = 1; i < prime; i++) {
      if ((i*v) % prime == 1)
	return i;
    }
    std::cerr << "Did not find multiplicative inverse for " << v << std::endl;
  }

  ValueType value;

};

*/


#define BUF_SIZE 1024

template<typename gtype, typename utype>
int generate_data(unsigned int seed, u8 data[][BUF_SIZE], int in_count, int recovery_count, int low_exponent) {
  int high_exponent = low_exponent + recovery_count - 1;

  // random input data
  srand(seed);

  for (int i = 0; i < in_count; i++) {
    for (int k = 0; k < BUF_SIZE; k++) {
      data[i][k] = (u8)(rand() % 256);
    }
  }
  // zero recovery
  for (int j = 0; j < recovery_count; j++) {
    for (int k = 0; k < BUF_SIZE; k++) {
      data[in_count + j][k] = (u8)0;
    }
  }


  ReedSolomon<gtype> rs_creator;

  //std::cout << "creator.setinput" << in_count << std::endl;
  if (!rs_creator.SetInput(in_count)) {
    std::cerr << "rs_creator.SetInput returned false";
    return 1;
  }
  //std::cout << "creator.setoutput" << low_exponent << " " << high_exponent << std::endl;
  if (!rs_creator.SetOutput(false, low_exponent, high_exponent)) {
    std::cerr << "rs_creator.SetOutput returned false";
    return 1;
  }
  //std::cout << "creator.compute" << std::endl;
  if (!rs_creator.Compute(0)) {
    std::cerr << "rs_creator.Compute returned false";
    return 1;
  }

  for (int i = 0; i < in_count; i++) {
    for (int j = 0; j < recovery_count; j++) {
	//std::cout << "creator.process " << BUF_SIZE << " " << i << " " << j << std::endl;
	rs_creator.Process(BUF_SIZE, i, &(data[i][0]), j, &(data[in_count + j][0]));
    }
  }

  return 0;
}


template<typename gtype, typename utype>
int init_repair_rs(ReedSolomon<gtype> &rs_repair, std::vector<bool> &in_present, std::vector<bool> &recovery_present, int low_exponent) {

  //std::cout << "Repairer.SetInput " << in_present.size();
  //for (unsigned int z = 0; z < in_present.size(); z++)
  //  std::cout << (in_present[z] ? " true": " false");
  //std::cout << std::endl;
  if (!rs_repair.SetInput(in_present)) {
    std::cerr << "rs_repair.SetInput returned false";
    return 1;
  }

  for (unsigned int j = 0; j < recovery_present.size(); j++) {
    //std::cout << "Repair.SetOutput true " << j << std::endl;
    if (recovery_present[j]) {
      if (!rs_repair.SetOutput(true, low_exponent + j)) {
	std::cerr << "rs_repair.SetOutput returned false for " << j;
	return 1;
      }
    }
  }

  //std::cout << "Repair.compute" << std::endl;
  if (!rs_repair.Compute(0)) {
    std::cerr << "rs_repair.Compute returned false";
    return 1;
  }

  return 0;
}


// Strange that "missing place" is 0,1,2,3...
// no matter what exponent or which in_present are false.
template<typename gtype, typename utype>
int recover_data(ReedSolomon<gtype> &rs_repair, int missing_place, u8 *buffer, u8 data[][BUF_SIZE], std::vector<bool> &in_present, std::vector<bool> &recovery_present) {
  memset(buffer, 0, BUF_SIZE);

  int index = 0;
  for (unsigned int i = 0; i < in_present.size(); i++) {
    if (in_present[i]) {
      //std::cout << "repair.process " << BUF_SIZE << " " << index << " " << 0 << std::endl;
      rs_repair.Process(BUF_SIZE, index, &(data[i][0]), missing_place, buffer);
      index++;
    }
  }
  for (unsigned int j = 0; j < recovery_present.size(); j++) {
    if (recovery_present[j]) {
      //std::cout << "repair.process " << BUF_SIZE << " " << index << " " << 0 << std::endl;
      rs_repair.Process(BUF_SIZE, index, &(data[in_present.size() + j][0]), missing_place, buffer);
      index++;
    }
  }

  return 0;
}


int compare_buffer(u8 *buffer, u8 *expected, const char *error_prefix) {
  for (int k = 0; k < BUF_SIZE; k++) {
    if (buffer[k] != expected[k]) {
      std::cerr << error_prefix << " mismatch at place " << k << std::endl;
      std::cerr << "  buffer had " << ((int) buffer[k]) << std::endl;
      std::cerr << "  expected " << ((int) expected[k]) << std::endl;
      return 1;
    }
  }

  return 0;
}



// 4 inputs, recover all possible cases of 2 missing inputs
template<typename gtype, typename utype>
int test1() {
  const int NUM_IN  = 4;
  const int NUM_REC = 2;  // recovery
  const int LOW_EXPONENT = 0;

  u8 data[NUM_IN + NUM_REC][BUF_SIZE];

  if (generate_data<gtype, utype>(873945932, data, NUM_IN, NUM_REC, LOW_EXPONENT))
    return 1;

  // loop over missing input blocks
  for (int missing1 = 0; missing1 < NUM_IN; missing1++) {
    for (int missing2 = missing1+1; missing2 < NUM_IN; missing2++) {

      std::vector<bool> in_present;
      for (int i = 0; i < NUM_IN; i++) {
	in_present.push_back(i != missing1 && i != missing2);
      }
      std::vector<bool> recovery_present;
      for (int i = 0; i < NUM_REC; i++) {
	recovery_present.push_back(true);
      }

      ReedSolomon<gtype> rs_repair;
      if (init_repair_rs<gtype,utype>(rs_repair, in_present, recovery_present, LOW_EXPONENT))
	return 1;

      u8 result[BUF_SIZE];
      if (recover_data<gtype,utype>(rs_repair, 0, result, data, in_present, recovery_present))
	return 1;
      if (compare_buffer(result, data[missing1], "test1 - missing1"))
	return 1;

      if (recover_data<gtype,utype>(rs_repair, 1, result, data, in_present, recovery_present))
	return 1;
      if (compare_buffer(result, data[missing2], "test1 - missing2"))
	return 1;
    }
  }

  return 0;
}



// recover when all inputs are missing
template<typename gtype, typename utype>
int test2() {
  const int NUM_IN  = 5;
  const int NUM_REC = 5;  // recovery
  const int LOW_EXPONENT = 0;

  u8 data[NUM_IN + NUM_REC][BUF_SIZE];

  if (generate_data<gtype, utype>(873945932, data, NUM_IN, NUM_REC, LOW_EXPONENT))
    return 1;

  std::vector<bool> in_present;
  for (int i = 0; i < NUM_IN; i++) {
    in_present.push_back(false);
  }
  std::vector<bool> recovery_present;
  for (int i = 0; i < NUM_REC; i++) {
    recovery_present.push_back(true);
  }

  ReedSolomon<gtype> rs_repair;
  if (init_repair_rs<gtype,utype>(rs_repair, in_present, recovery_present, LOW_EXPONENT))
    return 1;

  for (int i = 0; i < NUM_IN; i++) {
    u8 result[BUF_SIZE];
    if (recover_data<gtype,utype>(rs_repair, i, result, data, in_present, recovery_present))
      return 1;
    if (compare_buffer(result, data[i], "test2 - missing"))
      return 1;
  }

  return 0;
}


// too many recovery blocks
/* THIS OPERATION WAS ALLOWED, WITHOUT ANY WARNING
** I NEED TO CHANGE IT TO NOT BE ALLOWED.
template<typename gtype, typename utype>
int test3() {
  const int NUM_IN  = 4;
  const int NUM_REC = 2;  // recovery
  const int LOW_EXPONENT = 0;

  u8 data[NUM_IN + NUM_REC][BUF_SIZE];

  if (generate_data<gtype, utype>(873945932, data, NUM_IN, NUM_REC, LOW_EXPONENT))
    return 1;

  // loop over missing input blocks
  for (int missing1 = 0; missing1 < NUM_IN; missing1++) {
    std::cerr << "Processing " << missing1 << std::endl;

    std::vector<bool> in_present;
    for (int i = 0; i < NUM_IN; i++) {
      in_present.push_back(i != missing1);
    }
    std::vector<bool> recovery_present;
    for (int i = 0; i < NUM_REC; i++) {
      recovery_present.push_back(true);
    }

    ReedSolomon<gtype> rs_repair;
    if (init_repair_rs<gtype,utype>(rs_repair, in_present, recovery_present, LOW_EXPONENT))
      return 1;

    u8 result[BUF_SIZE];
    if (recover_data<gtype,utype>(rs_repair, 0, result, data, in_present, recovery_present))
      return 1;
    if (compare_buffer(result, data[missing1], "test3 - missing1"))
      return 1;
  }

  return 0;
}
*/



// Check that the correct constants are being used for Par2

//The test pretends there are 10 input blocks ("NUM_IN") and 1
//recovery block ("NUM_REC"), each 1024 bytes long ("BUF_SIZE"). These
//are all stored in data[11][BUF_SIZE], with the input blocks
//occupying data[0] through data[9] and the recovery block in
//data[10].

//The test zeroes out the input blocks and then writes a 1 into the
//first location of the first input block, and into the second
//location of the second input block, etc. It then generates the
//recovery block using many calls to ReedSolomon. When that happens,
//those 1s are multiplied by the coefficients for each input block. So
//the first location of recovery block holds the coefficient for the
//first input block, the second location has the coefficient for the
//second input block, etc. Those values are checked against the
//expected values passed to the function.

template<typename gtype, typename utype, int NUM_IN>
int test4(int *expected_bases) {
  const int NUM_REC = 1;  // recovery
  const int LOW_EXPONENT = 1;

  u8 data[NUM_IN + NUM_REC][BUF_SIZE];

  int high_exponent = LOW_EXPONENT + NUM_REC - 1;

  for (int i = 0; i < NUM_IN; i++) {
    // fill with zeros,
    for (int k = 0; k < BUF_SIZE; k++) {
      data[i][k] = (u8)0;
    }
    // EXCEPT write a (little endian) 1 in a different place for each file
    // In the i-th file, it is written into the i-th location
    data[i][sizeof(utype)*i] = (u8) 1;
  }
  // zero recovery
  for (int j = 0; j < NUM_REC; j++) {
    for (int k = 0; k < BUF_SIZE; k++) {
      data[NUM_IN + j][k] = (u8)0;
    }
  }


  ReedSolomon<gtype> rs_creator;

  //std::cout << "creator.setinput" << NUM_IN << std::endl;
  if (!rs_creator.SetInput(NUM_IN)) {
    std::cerr << "rs_creator.SetInput returned false";
    return 1;
  }
  //std::cout << "creator.setoutput" << LOW_EXPONENT << " " << high_exponent << std::endl;
  if (!rs_creator.SetOutput(false, LOW_EXPONENT, high_exponent)) {
    std::cerr << "rs_creator.SetOutput returned false";
    return 1;
  }
  //std::cout << "creator.compute" << std::endl;
  if (!rs_creator.Compute(0)) {
    std::cerr << "rs_creator.Compute returned false";
    return 1;
  }

  for (int i = 0; i < NUM_IN; i++) {
    for (int j = 0; j < NUM_REC; j++) {
	//std::cout << "creator.process " << BUF_SIZE << " " << i << " " << j << std::endl;
	rs_creator.Process(BUF_SIZE, i, &(data[i][0]), j, &(data[NUM_IN + j][0]));
    }
  }


  // The recovery file has exponent 1 and should
  // contain each base to the power 1.
  for (int i = 0; i < NUM_IN; i++) {
    // read little-endian value
    utype v = 0;
    for (size_t byte_index = 0; byte_index < sizeof(utype); byte_index++) {
      u8 byte = data[NUM_IN+0][sizeof(utype)*i + byte_index];
      v |= (((utype)byte) << (byte_index*8));
    }
    int base = v;
    if (base != expected_bases[i]) {
      std::cerr << "base at location " << i << " did not match expected." << std::endl;
      std::cerr << "   base     = " << base << std::endl;
      std::cerr << "   expected = " << expected_bases[i] << std::endl;
      return 1;
    }
  }

  return 0;
}



// Recovery blocks with the given exponents, made from NUM_IN input blocks,
// rebuilding the input blocks marked missing. Returns 0 when they are
// rebuilt, 2 when Compute refuses, and 1 on any other failure.
template<int NUM_IN, int NUM_REC>
int recover_with_exponents(const u16 *exponents, const bool *missing) {
  u8 data[NUM_IN + NUM_REC][BUF_SIZE];

  srand(20261027);
  for (int i = 0; i < NUM_IN; i++)
    for (int k = 0; k < BUF_SIZE; k++)
      data[i][k] = (u8)(rand() % 256);
  memset(data[NUM_IN], 0, sizeof(data[0]) * NUM_REC);

  ReedSolomon<Galois16> rs_creator;
  if (!rs_creator.SetInput(NUM_IN))
    return 1;
  for (int j = 0; j < NUM_REC; j++)
    if (!rs_creator.SetOutput(false, exponents[j]))
      return 1;
  if (!rs_creator.Compute(0))
    return 1;
  for (int i = 0; i < NUM_IN; i++)
    for (int j = 0; j < NUM_REC; j++)
      rs_creator.Process(BUF_SIZE, i, &(data[i][0]), j, &(data[NUM_IN + j][0]));

  std::vector<bool> in_present;
  for (int i = 0; i < NUM_IN; i++)
    in_present.push_back(!missing[i]);

  ReedSolomon<Galois16> rs_repair;
  if (!rs_repair.SetInput(in_present))
    return 1;
  for (int j = 0; j < NUM_REC; j++)
    if (!rs_repair.SetOutput(true, exponents[j]))
      return 1;
  if (!rs_repair.Compute(0))
    return 2;

  int missing_place = 0;
  for (int m = 0; m < NUM_IN; m++) {
    if (!missing[m])
      continue;

    u8 result[BUF_SIZE];
    memset(result, 0, BUF_SIZE);

    int index = 0;
    for (int i = 0; i < NUM_IN; i++)
      if (!missing[i])
        rs_repair.Process(BUF_SIZE, index++, &(data[i][0]), missing_place, result);
    for (u16 exponent : rs_repair.UsedExponents())
      for (int j = 0; j < NUM_REC; j++)
        if (exponents[j] == exponent)
          rs_repair.Process(BUF_SIZE, index++, &(data[NUM_IN + j][0]), missing_place, result);

    if (compare_buffer(result, data[m], "recover_with_exponents"))
      return 1;
    missing_place++;
  }

  return 0;
}

// Exponents 0 and 21845 give input blocks 0 and 2 (bases 2^1 and 2^4) the
// same pair of coefficients, so the matrix for those two is singular.
int test5() {
  const u16 exponents[2] = {0, 21845};
  const bool missing[3] = {true, false, true};

  return recover_with_exponents<3, 2>(exponents, missing) == 2 ? 0 : 1;
}

// With a third exponent the matrix for input blocks 0, 2 and 4 can be
// inverted, though its first two rows give a zero pivot in the second column.
int test6() {
  const u16 exponents[3] = {0, 21845, 21846};
  const bool missing[5] = {true, false, true, false, true};

  return recover_with_exponents<5, 3>(exponents, missing);
}

// A third recovery block stands in for exponent 21845, which cannot rebuild
// input blocks 0 and 2 together with exponent 0.
int test7() {
  const u16 exponents[3] = {0, 21845, 21846};
  const bool missing[3] = {true, false, true};

  return recover_with_exponents<3, 3>(exponents, missing);
}

// Three little endian words are each multiplied by the factor and added to the
// output, in buffers of exactly their length.
int test8() {
  ReedSolomon<Galois16> rs;
  const u16 factor = 0x1234;
  const u16 words[3] = {0x0001, 0xbeef, 0x8000};
  const u16 before[3] = {0x5555, 0x0f0f, 0xffff};

  std::unique_ptr<leu16[]> input(new leu16[3]);
  std::unique_ptr<leu16[]> output(new leu16[3]);
  for (int i = 0; i < 3; ++i) {
    input[i] = words[i];
    output[i] = before[i];
  }

  rs.MultiplyAdd(factor, sizeof(words), input.get(), output.get());

  for (int i = 0; i < 3; ++i) {
    const u16 expected = before[i] ^ (Galois16(factor) * Galois16(words[i])).Value();
    if (output[i] != expected) {
      std::cerr << "word " << i << " came out " << output[i] << ", not " << expected << std::endl;
      return 1;
    }
  }

  return 0;
}

int main() {
  if (test1<Galois8,u8>()) {
    std::cerr << "FAILED: test1(8)" << std::endl;
    return 1;
  }
  if (test1<Galois16,u16>()) {
    std::cerr << "FAILED: test1(16)" << std::endl;
    return 1;
  }

  if (test2<Galois8,u8>()) {
    std::cerr << "FAILED: test2(8)" << std::endl;
    return 1;
  }
  if (test2<Galois16,u16>()) {
    std::cerr << "FAILED: test2(16)" << std::endl;
    return 1;
  }

  // test3 used more parity blocks than missing source blocks.
  // The code should either work or not allow it.
  // Probably not allow it.
  //if (test3<Galois8,u8>()) return 1;  std::cout << "finished test 3(8)" << std::endl;
  //if (test3<Galois16,u16>()) return 1;  std::cout << "finished test 3(16)" << std::endl;

  // the values for Par1
  int expected_bases8[10] = {1,2,3,4,5,6,7,8,9,10};
  if (test4<Galois8,u8,10>(expected_bases8)) {
    std::cerr << "FAILED: test4(8)" << std::endl;
    return 1;
  }

  // from the Par2 standard
  int expected_bases16[10] = {2, 4, 16, 128, 256, 2048, 8192, 16384, 4107, 32856};
  if (test4<Galois16,u16,10>(expected_bases16)) {
    std::cerr << "FAILED: test4(16)" << std::endl;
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

  if (test7()) {
    std::cerr << "FAILED: test7" << std::endl;
    return 1;
  }

  if (test8()) {
    std::cerr << "FAILED: test8" << std::endl;
    return 1;
  }

  return 0;
}
