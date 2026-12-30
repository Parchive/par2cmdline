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


#include "libpar2internal.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <stdlib.h>
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "commandline.h"

using namespace par2;


// ComputeRecoveryBlockCount
// recoveryblockset = true
int test5() {
  u32 recoveryblockcount = 42;
  bool success = CommandLine::ComputeRecoveryBlockCount(std::cerr,
							&recoveryblockcount,
							100,
							4,
							0,
							scVariable,
							0,
							true,
							0,
							0,
							40,
							0);
  if (!success) {
    std::cerr << "ComputeRecoveryBlockCount failed test5.1" << std::endl;
    return 1;
  }
  if (recoveryblockcount != 42) {
    std::cerr << "ComputeRecoveryBlockCount should not overwrite recoveryblockcount" << std::endl;
    std::cerr << "   it returned " << recoveryblockcount << std::endl;
    return 1;
  }


  recoveryblockcount = 66000;
  success = CommandLine::ComputeRecoveryBlockCount(std::cerr,
							&recoveryblockcount,
							100,
							4,
							0,
							scVariable,
							0,
							true,
							0,
							0,
							40,
							0);
  if (success) {
    std::cerr << "ComputeRecoveryBlockCount should fail for too many blocks" << std::endl;
    return 1;
  }



  recoveryblockcount = 6000;
  success = CommandLine::ComputeRecoveryBlockCount(std::cerr,
							&recoveryblockcount,
							100,
							4,
							60000,
							scVariable,
							0,
							true,
							0,
							0,
							40,
							0);
  if (success) {
    std::cerr << "ComputeRecoveryBlockCount should fail for too high a coefficient" << std::endl;
    return 1;
  }

  return 0;
}

// ComputeRecoveryBlockCount
// redundancy > 0
int test6() {
  u32 recoveryblockcount = 0;
  bool success = CommandLine::ComputeRecoveryBlockCount(std::cerr,
							&recoveryblockcount,
							100,
							4,
							0,
							scVariable,
							0,
							false,
							1,
							0,
							40,
							0);
  if (!success) {
    std::cerr << "ComputeRecoveryBlockCount failed test5.1" << std::endl;
    return 1;
  }
  if (recoveryblockcount != 1) {
    std::cerr << "ComputeRecoveryBlockCount 1% of 100 is 1" << std::endl;
    std::cerr << "   it returned " << recoveryblockcount << std::endl;
    return 1;
  }

  recoveryblockcount = 0;
  success = CommandLine::ComputeRecoveryBlockCount(std::cerr,
							&recoveryblockcount,
							1000,
							4,
							0,
							scVariable,
							0,
							false,
							5,
							0,
							40,
							0);
  if (!success) {
    std::cerr << "ComputeRecoveryBlockCount failed test5.1" << std::endl;
    return 1;
  }
  if (recoveryblockcount != 50) {
    std::cerr << "ComputeRecoveryBlockCount 5% of 1000 is 50" << std::endl;
    std::cerr << "   it returned " << recoveryblockcount << std::endl;
    return 1;
  }


  recoveryblockcount = 0;
  success = CommandLine::ComputeRecoveryBlockCount(std::cerr,
							&recoveryblockcount,
							10,
							4,
							0,
							scVariable,
							0,
							false,
							1,
							0,
							40,
							0);
  if (!success) {
    std::cerr << "ComputeRecoveryBlockCount failed test5.1" << std::endl;
    return 1;
  }
  if (recoveryblockcount != 1) {
    std::cerr << "ComputeRecoveryBlockCount 1% of 10 is still positive" << std::endl;
    std::cerr << "   it returned " << recoveryblockcount << std::endl;
    return 1;
  }

  return 0;
}

// ComputeRecoveryBlockCount
// redundnacysize > 0
int test7_helper(int sourcefilecount,
		 int sourceblockcount,
		 int blocksize,
		 int redundancysize,
		 Scheme recoveryfilescheme,
		 int recoveryfilecount,
		 int largestfileblocks = 1)
{
  // main packet
  u64 criticalpacketsize = 76;
  // per source file: main packet contents, file desc, file slices header
  criticalpacketsize += sourcefilecount * 236; // 216 + filename length
  // per source block: file slices contents
  criticalpacketsize += sourceblockcount * 20;

  u32 recoveryblockcount;
  bool success = CommandLine::ComputeRecoveryBlockCount(std::cerr,
							&recoveryblockcount,
							sourceblockcount,
							blocksize,
							0,
							recoveryfilescheme,
							recoveryfilecount,
							false,
							0,
							redundancysize,
							(u64)largestfileblocks * blocksize,
							criticalpacketsize);
  if (!success) {
    std::cerr << "ComputeRecoveryBlockCount failed test7.1" << std::endl;
    return 1;
  }

  // The largest count whose files fit
  u32 expected = 0;
  for (u32 count = std::max(recoveryfilecount, 1); (u64)count * blocksize <= (u64)redundancysize; count++) {
    u64 usage;
    if (!ComputeRecoveryFilesSize(0,
				  &usage,
				  recoveryfilescheme,
				  recoveryfilecount,
				  count,
				  (u64)largestfileblocks * blocksize,
				  blocksize,
				  criticalpacketsize)) {
      std::cerr << "ComputeRecoveryFilesSize failed test7.2" << std::endl;
      return 1;
    }
    if (usage <= (u64)redundancysize)
      expected = count;
  }
  if (recoveryblockcount != expected) {
    std::cerr << "ComputeRecoveryBlockCount " << redundancysize << " data limit" << std::endl;
    std::cerr << "   but it returned " << recoveryblockcount << " blocks and not " << expected << std::endl;
    std::cerr << "        sourcefilecount=" << sourcefilecount << std::endl;
    std::cerr << "        sourceblockcount=" << sourceblockcount << std::endl;
    std::cerr << "        blocksize=" << blocksize << std::endl;
    std::cerr << "        recoveryfilecount=" << recoveryfilecount << std::endl;
    return 1;
  }

  return 0;
}

// ComputeRecoveryBlockCount
// redundnacysize > 0
// scUniform with number of recovery files already determined.
int test7() {
  // CD is 10 files, 600 source blocks, 1MB block size
  // Redundancys is 40MB in 5 files.

  //sourcefilecount, sourceblockcount, blocksize, redundancysize, recoveryfilescheme, recoveryfilecount
  if (test7_helper(10, 600, 1024*1024, 40*1024*1024, scUniform, 5))
    return 1;

  if (test7_helper( 1, 600, 1024*1024, 40*1024*1024, scUniform, 5))
    return 1;

  if (test7_helper(10,  60, 1024*1024, 40*1024*1024, scUniform, 5))
    return 1;

  if (test7_helper(10, 600,   16*1024, 40*1024*1024, scUniform, 5))
    return 1;

  if (test7_helper(10, 600, 1024*1024, 10*1024*1024, scUniform, 5))
    return 1;

  if (test7_helper(10, 600, 1024*1024, 40*1024*1024, scUniform, 2))
    return 1;


  // DVD is 1 files, 5000 source blocks, 1MB block size
  // Redundancys is 50MB in 5 files.
  if (test7_helper(1, 5000, 1024*1024, 50*1024*1024, scUniform, 5))
    return 1;


  // if redundancy size is too small, still have 1 block
  u32 recoveryblockcount;
  bool success = CommandLine::ComputeRecoveryBlockCount(std::cerr,
							&recoveryblockcount,
							1000,
							1024,
							0,
							scUniform,
							1,
							false,
							0,
							4,  // = redundancysize
							1024,
							0);
  if (!success) {
    std::cerr << "ComputeRecoveryBlockCount failed test5.1" << std::endl;
    return 1;
  }
  if (recoveryblockcount != 1) {
    std::cerr << "ComputeRecoveryBlockCount with small redundancy amount should still return 1" << std::endl;
    std::cerr << "   it returned " << recoveryblockcount << std::endl;
    return 1;
  }

  return 0;
}



// ComputeRecoveryBlockCount
// redundnacysize > 0
// scVariable with number of recovery files undetermined
int test8() {
  //sourcefilecount, sourceblockcount, blocksize, redundancysize, recoveryfilescheme, recoveryfilecount
  if (test7_helper(10, 600, 1024*1024, 40*1024*1024, scVariable, 0))
    return 1;

  if (test7_helper( 1, 600, 1024*1024, 40*1024*1024, scVariable, 0))
    return 1;

  if (test7_helper(10,  60, 1024*1024, 40*1024*1024, scVariable, 0))
    return 1;

  if (test7_helper(10, 600,   16*1024, 40*1024*1024, scVariable, 0))
    return 1;

  if (test7_helper(10, 600, 1024*1024, 10*1024*1024, scVariable, 0))
    return 1;


  if (test7_helper(1, 5000, 1024*1024, 50*1024*1024, scVariable, 0))
    return 1;

  // 200 blocks in files of 100 at most take less than 199 do
  if (test7_helper(1, 20000, 1000, 14300000, scLimited, 0, 100))
    return 1;

  return 0;
}


// calls Parse and expects it to fail.
// "arg" is command; spaces are used to separate argv words...
int test9_helper(const char *arg)
{
  // copy args into argc/argv format
  // buffer holds copy of arg, with ' ' replaced by '\0'
  const int len = strlen(arg);
  int argc = 0;
  char *buffer = new char[len+1];
  const char **argv = new const char*[len];
  argv[argc]=&(buffer[0]);
  argc++;
  for (int i = 0; i < len; i++) {
    buffer[i] = arg[i];
    if (buffer[i] == ' ') {
      buffer[i] = '\0';
      argv[argc] = &(buffer[i+1]);
      argc++;
    }
  }
  buffer[len] = '\0';

  CommandLine commandline;
  if (commandline.Parse(argc, argv)) {
    std::cout << "CommandLine should not have parsed: \"" << arg << "\"" << std::endl;
    return 1;
  }

  delete [] buffer;
  delete [] argv;

  return 0;
}


int test9() {
  // create input files, in case they are read.
  std::ofstream par2file;
  par2file.open("foo.par2");
  par2file << "dummy par2 file.  Just has to exist.";
  par2file.close();
  std::ofstream par2file_bar;
  par2file_bar.open("bar.par2");
  par2file_bar << "dummy par2 file.  Just has to exist.";
  par2file_bar.close();

  std::ofstream input1;
  input1.open("input1.txt");
  input1 << "commandline_test test9 input1.txt\n";
  input1.close();
  std::ofstream input2;
  input2.open("input2.txt");
  input2 << "commandline_test test9 input2.txt\n";
  input2.close();


  // mistaken call for help, version, etc.
  if (test9_helper("par2 -?"))
    return 1;
  if (test9_helper("par2 -v"))
    return 1;

  // missing operation
  if (test9_helper("par2"))
    return 1;
  if (test9_helper("par2 repairfoo.par"))
    return 1;
  if (test9_helper("par2 -p repairfoo.par"))
    return 1;
  if (test9_helper("par2 -b100 createfoo.par"))
    return 1;

  // missing parfile
  if (test9_helper("par2 repair"))
    return 1;
  if (test9_helper("par2repair"))
    return 1;
  if (test9_helper("par2 create"))
    return 1;
  if (test9_helper("par2create"))
    return 1;
  if (test9_helper("par2verify"))
    return 1;
  if (test9_helper("par2 verify"))
    return 1;
  if (test9_helper("par2 create "))
    return 1;

  // missing input files for create
  if (test9_helper("par2 create foo.par2"))
    return 1;

  // wrong options for the chosen operation
  if (test9_helper("par2 create -p foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -N foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -S100 foo.par2 input1.txt input2.txt"))
    return 1;
  // DO WE WANT TO ERROR OUT ON THIS CASE?
  //  if (test9_helper("par2 repair -abar.par2 foo.par2"))
  //    return 1;
  if (test9_helper("par2 repair -b100 foo.par2"))
    return 1;
  if (test9_helper("par2 repair -s100 foo.par2"))
    return 1;
  if (test9_helper("par2 repair -r5 foo.par2"))
    return 1;
  if (test9_helper("par2 repair -rg5 foo.par2"))
    return 1;
  if (test9_helper("par2 repair -c100 foo.par2"))
    return 1;
  if (test9_helper("par2 repair -f10 foo.par2"))
    return 1;
  if (test9_helper("par2 repair -u foo.par2"))
    return 1;
  if (test9_helper("par2 repair -l foo.par2"))
    return 1;
  if (test9_helper("par2 repair -n10 foo.par2"))
    return 1;
  if (test9_helper("par2 repair -R foo.par2"))
    return 1;

  // help or the version after the operation
  if (test9_helper("par2 create -h foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -V foo.par2 input1.txt input2.txt"))
    return 1;

  // a flag given a value
  if (test9_helper("par2 repair --purge=false foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create --uniform=0 foo.par2 input1.txt input2.txt"))
    return 1;

  // an option given twice
  if (test9_helper("par2 create -a foo.par2 -a bar.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -B . -B .. foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -t2 -t3 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -T2 --file-threads 3 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 repair -N -S8 -S16 foo.par2 input1.txt input2.txt"))
    return 1;

  // a basepath which is not a directory
  if (test9_helper("par2 create -B test9_no_such_dir foo.par2 input1.txt input2.txt"))
    return 1;

  // an option missing its value
  if (test9_helper("par2 create -B"))
    return 1;
  if (test9_helper("par2 create -c foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -f foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -a"))
    return 1;

  // bad combinations of options
  if (test9_helper("par2 create -v -q foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -q -v foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -v -v -q foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -q -q -v foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -b100 -s100 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -rg5 -c100 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -u -l foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -n10 -l foo.par2 input1.txt input2.txt"))
    return 1;

  // badly formatted options
  if (test9_helper("par2 create -zzz foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create --v foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -s3 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -m50m foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -rt5 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -bad foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -sad foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -rad foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -cad foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -fad foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -nad foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -t4x foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -rm foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -rmabc foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -m99999999999999999999 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -n99999999999 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -b40000 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -c65536 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -f65536 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -f65535 -c1 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -r5 --redundancy-size 1k foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create --redundancy-size 1x foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -rk0 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -r0 foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create --redundancy-size 0k foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create --block-count foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 create -i foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 verify -i foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 repair -i -N foo.par2 input1.txt input2.txt"))
    return 1;
  if (test9_helper("par2 repair -N -i foo.par2 input1.txt input2.txt"))
    return 1;


  // delete files that were created at start of test.
  remove("foo.par2");
  remove("bar.par2");
  remove("input1.txt");
  remove("input2.txt");
  return 0;
}


// calls Parse and expects it to call create
// "arg" is command; spaces are used to separate argv words...
int test10_helper(const char *arg,
		  const NoiseLevel noiselevel,
		  const size_t memorylimit,
		  const std::string &basepath,
		  const u32 nthreads,
		  const u32 filethreads,
		  const std::string &parfilename,
		  const std::vector<std::string> &extrafiles,
		  const u64 blocksize,
		  const u32 firstblock,
		  const Scheme recoveryfilescheme,
		  const u32 recoveryfilecount,
		  const u32 recoveryblockcount
		  )
{
  // copy args into argc/argv format
  // buffer holds copy of arg, with ' ' replaced by '\0'
  const int len = strlen(arg);
  int argc = 0;
  char *buffer = new char[len+1];
  const char **argv = new const char*[len];
  argv[argc]=&(buffer[0]);
  argc++;
  for (int i = 0; i < len; i++) {
    buffer[i] = arg[i];
    if (buffer[i] == ' ') {
      buffer[i] = '\0';
      argv[argc] = &(buffer[i+1]);
      argc++;
    }
  }
  buffer[len] = '\0';

  CommandLine commandline;
  if (!commandline.Parse(argc, argv)) {
    std::cout << "CommandLine said it was unable to parse \"" << arg << "\"" << std::endl;
    return 1;
  }

  if (commandline.GetVersion() != CommandLine::verPar2) {
    std::cout << "test10 fail version  arg=" << arg << std::endl;
    std::cout << commandline.GetVersion() << " != " << CommandLine::verPar2 << std::endl;
    return 1;
  }
  if (commandline.GetOperation() != CommandLine::opCreate) {
    std::cout << "test10 fail operation  arg=" << arg << std::endl;
    std::cout << commandline.GetOperation() << " != " << CommandLine::opCreate << std::endl;
    return 1;
  }

  if (commandline.GetNoiseLevel() != noiselevel) {
    std::cout << "test10 fail noiselevel  arg=" << arg << std::endl;
    std::cout << commandline.GetNoiseLevel() << " != " << noiselevel << std::endl;
    return 1;
  }
  if (commandline.GetMemoryLimit() != memorylimit) {
    std::cout << "test10 fail memorylimit  arg=" << arg << std::endl;
    std::cout << commandline.GetMemoryLimit() << " != " << memorylimit << std::endl;
    return 1;
  }
  if (commandline.GetBasePath() != basepath) {
    std::cout << "test10 fail basepath  arg=" << arg << std::endl;
    std::cout << commandline.GetBasePath() << " != " << basepath << std::endl;
    return 1;
  }
  if (commandline.GetNumThreads() != nthreads) {
    std::cout << "test10 fail nthreads  arg=" << arg << std::endl;
    std::cout << commandline.GetNumThreads() << " != " << nthreads << std::endl;
    return 1;
  }
  if (commandline.GetFileThreads() != filethreads) {
    std::cout << "test10 fail filethreads  arg=" << arg << std::endl;
    std::cout << commandline.GetFileThreads() << " != " << filethreads << std::endl;
    return 1;
  }
  if (commandline.GetParFilename() != parfilename) {
    std::cout << "test10 fail parfilename  arg=" << arg << std::endl;
    std::cout << commandline.GetParFilename() << " != " << parfilename << std::endl;
    return 1;
  }
  const std::vector<std::string> &extrafiles_returned = commandline.GetExtraFiles();
  if (extrafiles_returned.size() != extrafiles.size()) {
    std::cout << "test10 fail extrafiles.size()  arg=" << arg << std::endl;
    std::cout << extrafiles_returned.size() << " != " << extrafiles.size() << std::endl;
    return 1;
  }
  for (unsigned int i = 0; i < extrafiles.size(); i++) {
    if (extrafiles_returned[i] != extrafiles[i]) {
      std::cout << "test10 fail extrafiles[" << i << "]  arg=" << arg << std::endl;
      std::cout <<  extrafiles_returned[i] << " != " << extrafiles[i] << std::endl;
      return 1;
    }
  }
  if (commandline.GetBlockSize() != blocksize) {
    std::cout << "test10 fail blocksize  arg=" << arg << std::endl;
    std::cout << commandline.GetBlockSize() << " != " << blocksize << std::endl;
    return 1;
  }
  if (commandline.GetFirstRecoveryBlock() != firstblock) {
    std::cout << "test10 fail firstblock  arg=" << arg << std::endl;
    std::cout << commandline.GetFirstRecoveryBlock() << " != " << firstblock << std::endl;
    return 1;
  }
  if (commandline.GetRecoveryFileScheme() != recoveryfilescheme) {
    std::cout << "test10 fail recoveryfilescheme  arg=" << arg << std::endl;
    std::cout << commandline.GetRecoveryFileScheme() << " != " << recoveryfilescheme << std::endl;
    return 1;
  }
  if (commandline.GetRecoveryFileCount() != recoveryfilecount) {
    std::cout << "test10 fail recoveryfilecount  arg=" << arg << std::endl;
    std::cout << commandline.GetRecoveryFileCount() << " != " << recoveryfilecount << std::endl;
    return 1;
  }
  if (commandline.GetRecoveryBlockCount() != recoveryblockcount) {
    std::cout << "test10 fail recoveryblockcount  arg=" << arg << std::endl;
    std::cout << commandline.GetRecoveryBlockCount() << " != " << recoveryblockcount << std::endl;
    return 1;
  }


  delete [] buffer;
  delete [] argv;

  return 0;
}


// Test calls to "par2 create"
int test10() {
  // create input files, in case they are read.
  std::ofstream input1;
  input1.open("input1.txt");
  const char *input1_contents = "commandline_test test10 input1.txt\n";
  input1 << input1_contents;
  input1.close();
  std::ofstream input2;
  input2.open("input2.txt");
  const char *input2_contents = "commandline_test test10 input2.txt\n";
  input2 << input2_contents;
  input2.close();


  // Call once.  The results are used to initialize some defaults.
  int argc_for_defaults = 5;
  const char *argv_for_defaults[5] = {"par2", "create", "foo.par2", "input1.txt", "input2.txt"};
  CommandLine commandline_for_defaults;
  if (!commandline_for_defaults.Parse(argc_for_defaults, argv_for_defaults)) {
    std::cout << "CommandLine unable to fetch default values." << std::endl;
    return 1;
  }

  // Define the default values
  // (Using variable names makes it more obvious when
  // a non-default value is present in test.)
  const NoiseLevel default_noiselevel = nlNormal;
  const size_t default_memorylimit = commandline_for_defaults.GetMemoryLimit();
  const std::string &default_basepath = commandline_for_defaults.GetBasePath();
  const u32 default_nthreads = 0;
  const u32 default_filethreads = _FILE_THREADS;
  std::string default_parfilename = default_basepath + "foo";  // ".par2" is stripped.
  std::vector<std::string> default_extrafiles;
  default_extrafiles.push_back(default_basepath + "input1.txt");
  default_extrafiles.push_back(default_basepath + "input2.txt");
  const u64 default_blocksize = 4;  // tries to make 2000 blocks ... this is closest blocksize
  const u32 default_firstblock = 0;
  const Scheme default_recoveryfilescheme = scVariable;
  const u32 default_recoveryfilecount = 0;
  const u32 default_recoveryblockcount = 1; // tries to do 5% recovery data ... this is minimum value

  if (test10_helper("par2 create foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }


  // TODO: -B option

  // -v after the PAR2 file is the name of a file
  if (test10_helper("par2 create foo.par2 input1.txt input2.txt -v",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  if (test10_helper("par2 create -v foo.par2 input1.txt input2.txt",
		    nlNoisy,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }

  // -v -v
  if (test10_helper("par2 create -v -v foo.par2 input1.txt input2.txt",
		    nlDebug,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }

  // -q
  if (test10_helper("par2 create -q foo.par2 input1.txt input2.txt",
		    nlQuiet,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }

  // -q -q
  if (test10_helper("par2 create -q -q foo.par2 input1.txt input2.txt",
		    nlSilent,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }

  // -m option
  if (test10_helper("par2 create -m16 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    16*1024*1024,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }

  // -t option
  if (test10_helper("par2 create -t42 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    42,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  // more threads than the most are capped
  if (test10_helper("par2 create -t1000 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    256,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }

  // -T option
  if (test10_helper("par2 create -T42 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    42,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }

  // -- option
  if (test10_helper("par2 create -- foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  if (test10_helper("par2 create -- -foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_basepath + "-foo",
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  {// scope to hide variables
    std::ofstream dashinput2;
    dashinput2.open("-input2.txt");
    dashinput2 << "commandline_test test10 -input2.txt\n";
    dashinput2.close();

    std::vector<std::string> extrafiles;
    extrafiles.push_back(default_basepath + "input1.txt");
    extrafiles.push_back(default_basepath + "-input2.txt");
    if (test10_helper("par2 create foo.par2 input1.txt -- -input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
      return 1;
    }

    // delete file that was created.
    remove("-input2.txt");
  }
  if (test10_helper("par2 create -afoo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  int longestfilelen = std::max(strlen(input1_contents), strlen(input2_contents));
  int longestfilelen_rounded_up = longestfilelen;
  if (longestfilelen_rounded_up % 4 != 0) {
    longestfilelen_rounded_up += 4 - (longestfilelen_rounded_up % 4);
  }
  if (test10_helper("par2 create -b2 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    longestfilelen_rounded_up,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  if (test10_helper("par2 create --block-count=2 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    longestfilelen_rounded_up,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  if (test10_helper("par2 create --block-count 2 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    longestfilelen_rounded_up,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  if (test10_helper("par2 create -b 2 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    longestfilelen_rounded_up,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  if (test10_helper("par2 create -s8 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    8,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  int default_sourceblockcount = 0;
  default_sourceblockcount += strlen(input1_contents)/default_blocksize;
  if (strlen(input1_contents) % default_blocksize != 0)
    default_sourceblockcount++;
  default_sourceblockcount += strlen(input2_contents)/default_blocksize;
  if (strlen(input2_contents) % default_blocksize != 0)
    default_sourceblockcount++;
  if (test10_helper("par2 create -r100 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_sourceblockcount)) {   // recoverycount=sourcecount
    return 1;
  }
  const u32 optionr_recoveryblockcount = 14;

  if (test10_helper("par2 create -rk11 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    optionr_recoveryblockcount)) {
    return 1;
  }
  if (test10_helper("par2 create --redundancy-size 11k foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    optionr_recoveryblockcount)) {
    return 1;
  }
  if (test10_helper("par2 create -c42 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    42)) {
    return 1;
  }
  if (test10_helper("par2 create -c 42 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    42)) {
    return 1;
  }
  if (test10_helper("par2 create -f42 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    42,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  if (test10_helper("par2 create -f 42 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    42,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  // a set can have 65535 recovery blocks, more than the 32768 source blocks
  if (test10_helper("par2 create -c65535 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    65535)) {
    return 1;
  }
  if (test10_helper("par2 create -f65534 -c1 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    65534,
		    default_recoveryfilescheme,
		    default_recoveryfilecount,
		    1)) {
    return 1;
  }
  if (test10_helper("par2 create -u foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    scUniform,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  if (test10_helper("par2 create -l foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    scLimited,
		    default_recoveryfilecount,
		    default_recoveryblockcount)) {
    return 1;
  }
  if (test10_helper("par2 create -n31 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    default_blocksize,
		    default_firstblock,
		    scUniform, // when recovery file number is set the scheme is uniform
		    31,
		    default_recoveryblockcount)) {
    return 1;
  }


  // TODO: Test "-R" option (Recurse into subdirectories)


  // delete files that were created at start of test.
  remove("input1.txt");
  remove("input2.txt");
  return 0;
}



// calls Parse and expects it to call repair/verify
// "arg" is command; spaces are used to separate argv words...
int test11_helper(const char *arg,
		  const NoiseLevel noiselevel,
		  const size_t memorylimit,
		  const std::string &basepath,
		  const u32 nthreads,
		  const u32 filethreads,
		  const std::string &parfilename,
		  const std::vector<std::string> &extrafiles,
		  const CommandLine::Version version,
		  const CommandLine::Operation operation,
		  const bool purgefiles,
		  const bool skipdata,
		  const u64 skipleaway
		  )
{
  // copy args into argc/argv format
  // buffer holds copy of arg, with ' ' replaced by '\0'
  const int len = strlen(arg);
  int argc = 0;
  char *buffer = new char[len+1];
  const char **argv = new const char*[len];
  argv[argc]=&(buffer[0]);
  argc++;
  for (int i = 0; i < len; i++) {
    buffer[i] = arg[i];
    if (buffer[i] == ' ') {
      buffer[i] = '\0';
      argv[argc] = &(buffer[i+1]);
      argc++;
    }
  }
  buffer[len] = '\0';

  CommandLine commandline;
  if (!commandline.Parse(argc, argv)) {
    std::cout << "CommandLine said it was unable to parse \"" << arg << "\"" << std::endl;
    return 1;
  }


  if (commandline.GetVersion() != version) {
    std::cout << "test11 fail version  arg=" << arg << std::endl;
    std::cout << commandline.GetVersion() << " != " << version << std::endl;
    return 1;
  }
  if (commandline.GetOperation() != operation) {
    std::cout << "test11 fail operation  arg=" << arg << std::endl;
    std::cout << commandline.GetOperation() << " != " << operation << std::endl;
    return 1;
  }

  if (commandline.GetNoiseLevel() != noiselevel) {
    std::cout << "test11 fail noiselevel  arg=" << arg << std::endl;
    std::cout << commandline.GetNoiseLevel() << " != " << noiselevel << std::endl;
    return 1;
  }
  if (commandline.GetMemoryLimit() != memorylimit) {
    std::cout << "test11 fail memorylimit  arg=" << arg << std::endl;
    std::cout << commandline.GetMemoryLimit() << " != " << memorylimit << std::endl;
    return 1;
  }
  if (commandline.GetBasePath() != basepath) {
    std::cout << "test11 fail basepath  arg=" << arg << std::endl;
    std::cout << commandline.GetBasePath() << " != " << basepath << std::endl;
    return 1;
  }
  if (commandline.GetNumThreads() != nthreads) {
    std::cout << "test11 fail nthreads  arg=" << arg << std::endl;
    std::cout << commandline.GetNumThreads() << " != " << nthreads << std::endl;
    return 1;
  }
  if (commandline.GetFileThreads() != filethreads) {
    std::cout << "test11 fail filethreads  arg=" << arg << std::endl;
    std::cout << commandline.GetFileThreads() << " != " << filethreads << std::endl;
    return 1;
  }
  if (commandline.GetParFilename() != parfilename) {
    std::cout << "test11 fail parfilename  arg=" << arg << std::endl;
    std::cout << commandline.GetParFilename() << " != " << parfilename << std::endl;
    return 1;
  }
  const std::vector<std::string> &extrafiles_returned = commandline.GetExtraFiles();
  if (extrafiles_returned.size() != extrafiles.size()) {
    std::cout << "test11 fail extrafiles.size()  arg=" << arg << std::endl;
    std::cout << extrafiles_returned.size() << " != " << extrafiles.size() << std::endl;
    return 1;
  }
  for (unsigned int i = 0; i < extrafiles.size(); i++) {
    if (extrafiles_returned[i] != extrafiles[i]) {
      std::cout << "test11 fail extrafiles[" << i << "]  arg=" << arg << std::endl;
      std::cout <<  extrafiles_returned[i] << " != " << extrafiles[i] << std::endl;
      return 1;
    }
  }

  if (commandline.GetPurgeFiles() != purgefiles) {
    std::cout << "test11 fail purgefiles  arg=" << arg << std::endl;
    std::cout << commandline.GetPurgeFiles() << " != " << purgefiles << std::endl;
    return 1;
  }

  if (version == CommandLine::verPar2) {
    if (commandline.GetSkipData() != skipdata) {
      std::cout << "test11 fail skipdata  arg=" << arg << std::endl;
      std::cout << commandline.GetSkipData() << " != " << skipdata << std::endl;
      return 1;
    }
    if (commandline.GetSkipLeaway() != skipleaway) {
      std::cout << "test11 fail skipleaway  arg=" << arg << std::endl;
      std::cout << commandline.GetSkipLeaway() << " != " << skipleaway << std::endl;
      return 1;
    }
  }

  delete [] buffer;
  delete [] argv;

  return 0;
}



// test calls to repair/verify
int test11() {
  // create input files, in case they are read.
  std::ofstream par2file;
  par2file.open("foo.par2");
  par2file << "dummy par2 file.  Just has to exist.";
  par2file.close();

  std::ofstream input1;
  input1.open("input1.txt");
  const char *input1_contents = "commandline_test test11 input1.txt\n";
  input1 << input1_contents;
  input1.close();
  std::ofstream input2;
  input2.open("input2.txt");
  const char *input2_contents = "commandline_test test11 input2.txt\n";
  input2 << input2_contents;
  input2.close();

  // Call once.  The results are used to initialize some defaults.
  int argc_for_defaults = 5;
  const char *argv_for_defaults[5] = {"par2", "repair", "foo.par2", "input1.txt", "input2.txt"};
  CommandLine commandline_for_defaults;
  if (!commandline_for_defaults.Parse(argc_for_defaults, argv_for_defaults)) {
    std::cout << "CommandLine unable to fetch default values." << std::endl;
    return 1;
  }


  // Define the default values
  // (Using variable names makes it more obvious when
  // a non-default value is present in test.)
  const NoiseLevel default_noiselevel = nlNormal;
  const size_t default_memorylimit = commandline_for_defaults.GetMemoryLimit();
  const std::string &default_basepath = commandline_for_defaults.GetBasePath();
  const u32 default_nthreads = 0;
  const u32 default_filethreads = _FILE_THREADS;
  std::string default_parfilename = "foo.par2"; // relative path, par2 is NOT stripped.
  std::vector<std::string> default_extrafiles;
  default_extrafiles.push_back(default_basepath + "input1.txt");
  default_extrafiles.push_back(default_basepath + "input2.txt");
  bool default_purgefiles = false;
  bool default_skipdata = false;
  u64 default_skipleaway = 0;

  if (test11_helper("par2 repair foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }

  // TODO: -B option

  // -v
  if (test11_helper("par2 repair -v foo.par2 input1.txt input2.txt",
		    nlNoisy,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  if (test11_helper("par2 verify -v foo.par2 input1.txt input2.txt",
		    nlNoisy,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opVerify,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  // -v -v
  if (test11_helper("par2 repair -v -v foo.par2 input1.txt input2.txt",
		    nlDebug,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  // -q
  if (test11_helper("par2 repair -q foo.par2 input1.txt input2.txt",
		    nlQuiet,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  // -q -q
  if (test11_helper("par2 repair -q -q foo.par2 input1.txt input2.txt",
		    nlSilent,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  // -m
  if (test11_helper("par2 repair -m16 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    16*1024*1024,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  // -t
  if (test11_helper("par2 repair -t42 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    42,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  // -T
  if (test11_helper("par2 repair -T42 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    42,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  // --
  if (test11_helper("par2 repair -- foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  {// scope to hide variables
    std::ofstream dashpar2file;
    dashpar2file.open("-foo.par2");
    dashpar2file << "anything\n";
    dashpar2file.close();

    if (test11_helper("par2 repair -- -foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    "-foo.par2",
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
      return 1;
    }

    remove("-foo.par2");
  }
  { // scope to hide variables
    std::ofstream dashinput2;
    dashinput2.open("-input2.txt");
    dashinput2 << "commandline_test test11 -input2.txt\n";
    dashinput2.close();

    std::vector<std::string> extrafiles;
    extrafiles.push_back(default_basepath + "input1.txt");
    extrafiles.push_back(default_basepath + "-input2.txt");

    if (test11_helper("par2 repair foo.par2 input1.txt -- -input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
      return 1;
    }

    // delete file that was created.
    remove("-input2.txt");
  }
  // -p
  if (test11_helper("par2 repair -p foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    true,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  // -p after the PAR2 file is the name of a file
  if (test11_helper("par2 repair foo.par2 input1.txt input2.txt -p",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  // Do we want -p with verify??
  if (test11_helper("par2 verify -p foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opVerify,
		    true,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  // -N
  if (test11_helper("par2 repair -N foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    true,
		    64) // this value should be a named constant somewhere.
      ) {
    return 1;
  }
  // -S, after -N or before it
  if (test11_helper("par2 repair -S42 -N foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    true,
		    42)) {
    return 1;
  }
  if (test11_helper("par2 repair -N -S42 foo.par2 input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    default_parfilename,
		    default_extrafiles,
		    CommandLine::verPar2,
		    CommandLine::opRepair,
		    default_purgefiles,
		    true,
		    42)) {
    return 1;
  }

  // remove par2 file
  remove("foo.par2");

  // Create par1 file.  Do a few tests.
  //
  std::ofstream par1file;
  par1file.open("bar.par");
  par1file << "dummy par1 file.  Just has to exist.";
  par1file.close();

  if (test11_helper("par2 repair bar.par input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    "bar.par",
		    default_extrafiles,
		    CommandLine::verPar1,
		    CommandLine::opRepair,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }
  if (test11_helper("par2 verify bar.par input1.txt input2.txt",
		    default_noiselevel,
		    default_memorylimit,
		    default_basepath,
		    default_nthreads,
		    default_filethreads,
		    "bar.par",
		    default_extrafiles,
		    CommandLine::verPar1,
		    CommandLine::opVerify,
		    default_purgefiles,
		    default_skipdata,
		    default_skipleaway)) {
    return 1;
  }


  remove("bar.par");
  remove("input1.txt");
  remove("input2.txt");
  return 0;
}

// test calls to print help, version
int test12() {
  int argc_for_help = 2;
  const char *argv_for_help[5] = {"par2", "--help"};
  CommandLine commandline_for_help;
  if (!commandline_for_help.Parse(argc_for_help, argv_for_help)) {
    std::cout << "CommandLine failed for help" << std::endl;
    return 1;
  }

  int argc_for_h = 2;
  const char *argv_for_h[5] = {"par2", "-h"};
  CommandLine commandline_for_h;
  if (!commandline_for_h.Parse(argc_for_h, argv_for_h)) {
    std::cout << "CommandLine failed for h." << std::endl;
    return 1;
  }

  int argc_for_help2 = 2;
  const char *argv_for_help2[5] = {"par2create", "--help"};
  CommandLine commandline_for_help2;
  if (!commandline_for_help2.Parse(argc_for_help2, argv_for_help2)) {
    std::cout << "CommandLine failed for help (par2create)." << std::endl;
    return 1;
  }

  int argc_for_version = 2;
  const char *argv_for_version[5] = {"par2", "--version"};
  CommandLine commandline_for_version;
  if (!commandline_for_version.Parse(argc_for_version, argv_for_version)) {
    std::cout << "CommandLine failed for version." << std::endl;
    return 1;
  }

  int argc_for_V = 2;
  const char *argv_for_V[5] = {"par2", "-V"};
  CommandLine commandline_for_V;
  if (!commandline_for_V.Parse(argc_for_V, argv_for_V)) {
    std::cout << "CommandLine failed for v." << std::endl;
    return 1;
  }

  int argc_for_VV = 2;
  const char *argv_for_VV[5] = {"par2", "-VV"};
  CommandLine commandline_for_VV;
  if (!commandline_for_VV.Parse(argc_for_VV, argv_for_VV)) {
    std::cout << "CommandLine failed for v." << std::endl;
    return 1;
  }

  int argc_for_version2 = 2;
  const char *argv_for_version2[5] = {"par2create", "--version"};
  CommandLine commandline_for_version2;
  if (!commandline_for_version2.Parse(argc_for_version2, argv_for_version2)) {
    std::cout << "CommandLine failed for version (par2create)." << std::endl;
    return 1;
  }


  return 0;
}


#ifndef _WIN32
int test13_helper(const char *arg, const std::vector<std::string> &extrafiles)
{
  // copy args into argc/argv format
  // buffer holds copy of arg, with ' ' replaced by '\0'
  const int len = strlen(arg);
  int argc = 0;
  char *buffer = new char[len+1];
  const char **argv = new const char*[len];
  argv[argc]=&(buffer[0]);
  argc++;
  for (int i = 0; i < len; i++) {
    buffer[i] = arg[i];
    if (buffer[i] == ' ') {
      buffer[i] = '\0';
      argv[argc] = &(buffer[i+1]);
      argc++;
    }
  }
  buffer[len] = '\0';

  CommandLine commandline;
  if (!commandline.Parse(argc, argv)) {
    std::cout << "CommandLine said it was unable to parse \"" << arg << "\"" << std::endl;
    return 1;
  }

  if (!commandline.GetFollowLinks()) {
    std::cout << "test13 fail followlinks  arg=" << arg << std::endl;
    return 1;
  }

  if (commandline.GetExtraFiles() != extrafiles) {
    std::cout << "test13 fail extrafiles  arg=" << arg << std::endl;
    return 1;
  }

  delete [] buffer;
  delete [] argv;

  return 0;
}
#endif


// test the "-L" (follow symlinks) option
int test13() {
#ifndef _WIN32
  // create an input file and a symlink to it.
  std::ofstream input1;
  input1.open("test13_input1.txt");
  input1 << "commandline_test test13 input1.txt\n";
  input1.close();
  remove("test13_link1.txt");
  if (0 != symlink("test13_input1.txt", "test13_link1.txt")) {
    std::cout << "Could not create symlink test13_link1.txt" << std::endl;
    return 1;
  }

  // -L is only allowed when creating.
  if (test9_helper("par2 repair -L foo.par2 test13_link1.txt"))
    return 1;
  if (test9_helper("par2 verify -L foo.par2 test13_link1.txt"))
    return 1;

  // without -L, a symlink is not accepted as a source file
  // (so create fails because there are no source files).
  if (test9_helper("par2 create foo.par2 test13_link1.txt"))
    return 1;

  // with -L, a symlink to a file is accepted as a source file.
  std::vector<std::string> extrafiles;
  extrafiles.push_back(DiskFile::GetCanonicalPathname("test13_link1.txt"));
  if (test13_helper("par2 create -L foo.par2 test13_link1.txt", extrafiles))
    return 1;

  // delete files that were created at start of test.
  remove("test13_input1.txt");
  remove("test13_link1.txt");
#endif
  return 0;
}


// test which names on the command line are said to be missing
int test14() {
#ifndef _WIN32
  std::ofstream input1;
  input1.open("test14_input1.txt");
  input1 << "commandline_test test14 input1.txt\n";
  input1.close();
  mkdir("test14_dir", 0755);
  remove("test14_missing.txt");

  const char *argv[] = {"par2", "create", "test14.par2", "test14_input1.txt", "test14_dir", "test14_missing.txt"};
  std::ostringstream sout, serr;
  CommandLine commandline(sout, serr);
  if (!commandline.Parse(sizeof(argv) / sizeof(argv[0]), argv)) {
    std::cout << "test14 could not parse: " << serr.str() << std::endl;
    return 1;
  }

  // a directory without -R is not taken, but it is there
  if (sout.str().find("non-existent source file: test14_dir") != std::string::npos) {
    std::cout << "test14 said an existing directory does not exist" << std::endl;
    return 1;
  }
  if (sout.str().find("non-existent source file: test14_missing.txt") == std::string::npos) {
    std::cout << "test14 did not say a missing file does not exist" << std::endl;
    return 1;
  }

  // nothing is said with -q, nor of a "--" after the PAR2 file
  const char *quietargv[] = {"par2", "create", "-q", "test14.par2", "test14_input1.txt", "test14_missing.txt", "*.test14"};
  const char *dashargv[] = {"par2", "create", "test14.par2", "test14_input1.txt", "--", "test14_input1.txt"};
  for (int quiet = 0; quiet < 2; quiet++) {
    std::ostringstream said, errors;
    CommandLine line(said, errors);
    const char * const *args = quiet ? quietargv : dashargv;
    const int count = quiet ? sizeof(quietargv) / sizeof(quietargv[0]) : sizeof(dashargv) / sizeof(dashargv[0]);
    if (!line.Parse(count, args)) {
      std::cout << "test14 could not parse: " << errors.str() << std::endl;
      return 1;
    }
    if (said.str().find("No files match") != std::string::npos ||
        said.str().find("non-existent") != std::string::npos) {
      std::cout << "test14 said a name is missing: " << said.str() << std::endl;
      return 1;
    }
  }

  // a list's lines are trimmed, including a CRLF line ending
  std::ofstream list;
  list.open("test14_list.txt", std::ios::binary);
  list << "  test14_input1.txt \r\n\r\n";
  list.close();
  const char *listargv[] = {"par2", "create", "test14.par2", "@test14_list.txt"};
  std::ostringstream listout, listerr;
  CommandLine listline(listout, listerr);
  if (!listline.Parse(sizeof(listargv) / sizeof(listargv[0]), listargv) ||
      listline.GetExtraFiles().size() != 1) {
    std::cout << "test14 did not take the file in the list: " << listout.str() << listerr.str() << std::endl;
    return 1;
  }
  remove("test14_list.txt");

  remove("test14_input1.txt");
  rmdir("test14_dir");
#endif
  return 0;
}


// -i and --in-place both ask for in-place repair
int test15() {
  std::ofstream("test15.par2").close();

  int failed = 0;
  for (const char *option : {"-i", "--in-place"}) {
    const char *argv[] = {"par2", "repair", option, "test15.par2"};
    std::ostringstream sout, serr;
    CommandLine commandline(sout, serr);
    if (!commandline.Parse(4, argv) || !commandline.GetInPlaceRepair()) {
      std::cout << "test15 did not take " << option << ": " << serr.str() << std::endl;
      failed = 1;
    }
  }

  remove("test15.par2");
  return failed;
}

// On Windows a file is under the basepath whatever the case of either
int test16() {
#ifdef _WIN32
  ::CreateDirectoryW(L"test16_Dir", NULL);
  std::ofstream("test16_Dir\\input.txt") << "commandline_test test16\n";

  const std::vector<std::vector<const char *>> lines = {
    {"par2", "create", "-B", "test16_dir", "test16.par2", "test16_Dir\\input.txt", "test16_DIR\\input.txt"},
    {"par2", "create", "test16_dir\\test16.par2", "test16_Dir\\input.txt"},
  };

  int failed = 0;
  for (const auto &argv : lines) {
    std::ostringstream sout, serr;
    CommandLine commandline(sout, serr);
    if (!commandline.Parse((int)argv.size(), argv.data())) {
      std::cout << "test16 could not parse: " << sout.str() << serr.str() << std::endl;
      failed = 1;
      continue;
    }

    const std::vector<std::string> expected = {commandline.GetBasePath() + "input.txt"};
    if (commandline.GetExtraFiles() != expected) {
      std::cout << "test16 did not take the file once, as the basepath spells it: " << sout.str() << std::endl;
      failed = 1;
    }
  }

  remove("test16_Dir\\input.txt");
  ::RemoveDirectoryW(L"test16_Dir");
  return failed;
#else
  return 0;
#endif
}

// A basepath of "." or ".." is the directory it names
int test17() {
  std::ofstream("test17_input.txt") << "commandline_test test17\n";
  const std::vector<std::string> expected = {DiskFile::GetCanonicalPathname("test17_input.txt")};

  int failed = 0;
  for (const char *basepath : {".", ".."}) {
    const char *argv[] = {"par2", "create", "-B", basepath, "test17.par2", "test17_input.txt"};
    std::ostringstream sout, serr;
    CommandLine commandline(sout, serr);
    if (!commandline.Parse(6, argv) || commandline.GetExtraFiles() != expected) {
      std::cout << "test17 did not take the file with -B " << basepath << ": " << sout.str() << serr.str() << std::endl;
      failed = 1;
    }
  }

  remove("test17_input.txt");
  return failed;
}

// Create a set as the options ask for with recoveryblocks recovery blocks, and
// return the size of its files, which are deleted
static u64 test18_size(const CommandLine &commandline, u32 recoveryblocks) {
  Par2Creator creator(commandline.GetBasePath());
  creator.SetSourceFiles(commandline.GetExtraFiles());
  creator.SetBlockSize(commandline.GetBlockSize());
  creator.SetRecoveryBlockCount(recoveryblocks);
  creator.SetRecoveryFileScheme(commandline.GetRecoveryFileScheme(), commandline.GetRecoveryFileCount());
  if (creator.Create(commandline.GetParFilename() + ".par2") != eSuccess)
    return 0;

  u64 size = 0;
  std::unique_ptr<std::list<std::string> > files(DiskFile::FindFiles(commandline.GetBasePath(), "test18.*par2", false));
  for (const std::string &file : *files) {
    size += DiskFile::GetFileSize(file);
    remove(file.c_str());
  }
  return size;
}

// The files come to no more than the size asked for, but would with another
// recovery block
int test18() {
  std::vector<std::string> sources;
  for (int i = 0; i < 40; i++) {
    sources.push_back("test18_input" + std::to_string(i) + ".data");
    std::ofstream(sources.back(), std::ofstream::binary) << std::string(i < 4 ? 10000 : 10, (char)('a' + i));
  }

  int result = 0;
  const std::vector<std::pair<const char*, u64> > sizes = {{"1k", 1024}, {"200k", 200 * 1024}, {"1m", 1024 * 1024}};
  for (const char *scheme : {"-v", "-u", "-l", "-n1", "-n5"}) {
    for (const auto &size : sizes) {
      std::vector<const char*> argv = {"par2", "create", scheme, "-s100", "--redundancy-size", size.first, "test18.par2"};
      for (const std::string &source : sources)
        argv.push_back(source.c_str());

      std::ostringstream sout, serr;
      CommandLine commandline(sout, serr);
      if (!commandline.Parse((int)argv.size(), argv.data())) {
        std::cout << "test18 did not parse " << scheme << " with " << size.first << ": " << serr.str() << std::endl;
        result = 1;
        continue;
      }

      // Only the smallest size is too small for one recovery block in each file
      const u32 blocks = commandline.GetRecoveryBlockCount();
      const bool warned = serr.str().find("WARNING") != std::string::npos;
      const u64 total = test18_size(commandline, blocks);
      bool good;
      if (size.second == 1024)
        good = warned && blocks == std::max<u32>(commandline.GetRecoveryFileCount(), 1);
      else
        good = !warned && total > 0 && total <= size.second && test18_size(commandline, blocks + 1) > size.second;

      if (!good) {
        std::cout << "test18 " << scheme << " with " << size.first << " gave " << blocks << " blocks in " << total << " bytes" << (warned ? " and warned" : "") << std::endl;
        result = 1;
      }
    }
  }

  for (const std::string &source : sources)
    remove(source.c_str());
  return result;
}

int main() {
  std::cout << "Tests 1 through 4 were moved to libpar2_test." << std::endl;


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

  if (test9()) {
    std::cerr << "FAILED: test9" << std::endl;
    return 1;
  }
  if (test10()) {
    std::cerr << "FAILED: test10" << std::endl;
    return 1;
  }
  if (test11()) {
    std::cerr << "FAILED: test11" << std::endl;
    return 1;
  }
  if (test12()) {
    std::cerr << "FAILED: test12" << std::endl;
    return 1;
  }
  if (test13()) {
    std::cerr << "FAILED: test13" << std::endl;
    return 1;
  }
  if (test14()) {
    std::cerr << "FAILED: test14" << std::endl;
    return 1;
  }
  if (test15()) {
    std::cerr << "FAILED: test15" << std::endl;
    return 1;
  }
  if (test16()) {
    std::cerr << "FAILED: test16" << std::endl;
    return 1;
  }
  if (test17()) {
    std::cerr << "FAILED: test17" << std::endl;
    return 1;
  }
  if (test18()) {
    std::cerr << "FAILED: test18" << std::endl;
    return 1;
  }

  std::cout << "SUCCESS: commandline_test complete." << std::endl;

  return 0;
}
