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


#include <iostream>
#include <fstream>
#include <chrono>
#include <iterator>
#include <stdexcept>
#include <stdlib.h>



#include "libpar2internal.h"

using namespace par2;


// ComputeRecoveryFileCount
// check when it returns false.
int test1() {
  u32 recoveryfilecount = 0;
  bool success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scUnknown,
						       1,
						       1,
						       1);
  if (success) {
    std::cerr << "ComputeRecoveryFileCount worked for unknown scheme" << std::endl;
    return 1;
  }

  recoveryfilecount = 10;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scVariable,
						       4,
						       4,
						       4);
  if (success) {
    std::cerr << "ComputeRecoveryFileCount worked with more files than blocks!" << std::endl;
    return 1;
  }

  return 0;
}


// ComputeRecoveryFileCount
// scVariable
int test2() {
  u32 recoveryfilecount = 0;
  bool success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scVariable,
						       0,
						       4,
						       4);
  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 0) {
    std::cerr << "ComputeRecoveryFileCount for 0 blocks should return 0" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scVariable,
						       8,
						       4,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 4) {
    std::cerr << "ComputeRecoveryFileCount for 8 blocks should return 4" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scVariable,
						       15,
						       4,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 4) {
    std::cerr << "ComputeRecoveryFileCount for 15 blocks should return 4" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }


  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scVariable,
						       64,
						       4,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 7) {
    std::cerr << "ComputeRecoveryFileCount for 64 blocks should return 7" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scVariable,
						       127,
						       4,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 7) {
    std::cerr << "ComputeRecoveryFileCount for 127 blocks should return 7" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  return 0;
}

// ComputeRecoveryFileCount
// scUniform
// Doesn't matter the value - long as it's zero at zero and positive after.
int test3() {
  u32 recoveryfilecount = 0;
  bool success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scUniform,
						       0,
						       4,
						       4);
  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 0) {
    std::cerr << "ComputeRecoveryFileCount for 0 blocks should return 0" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scUniform,
						       1,
						       4,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount == 0) {
    std::cerr << "ComputeRecoveryFileCount for 1 block should a positive value" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }


  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scUniform,
						       8,
						       4,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount == 0) {
    std::cerr << "ComputeRecoveryFileCount for 8 blocks should a positive value" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  return 0;
}


// ComputeRecoveryFileCount
// scLimited
// Same as variable with big files
// But differs for smaller ones.
int test4() {
  u32 recoveryfilecount = 0;
  bool success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scLimited,
						       0,
						       4096,
						       4);
  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 0) {
    std::cerr << "ComputeRecoveryFileCount for 0 blocks should return 0" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scLimited,
						       8,
						       4096,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 4) {
    std::cerr << "ComputeRecoveryFileCount for 8 blocks should return 4" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scLimited,
						       15,
						       4096,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 4) {
    std::cerr << "ComputeRecoveryFileCount for 15 blocks should return 4" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }


  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scLimited,
						       64,
						       4096,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 7) {
    std::cerr << "ComputeRecoveryFileCount for 64 blocks should return 7" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scLimited,
						       127,
						       4096,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 7) {
    std::cerr << "ComputeRecoveryFileCount for 127 blocks should return 7" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }


  // smaller largest files
  // 1 2 4 8 10 10 10...
  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scLimited,
						       8,
						       40,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 4) {
    std::cerr << "ComputeRecoveryFileCount for 127 blocks should return 7" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scLimited,
						       15,
						       40,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 4) {
    std::cerr << "ComputeRecoveryFileCount for 127 blocks should return 7" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scLimited,
						       16,
						       40,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 5) {
    std::cerr << "ComputeRecoveryFileCount for 127 blocks should return 7" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scLimited,
						       25,
						       40,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 5) {
    std::cerr << "ComputeRecoveryFileCount for 127 blocks should return 7" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scLimited,
						       26,
						       40,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 6) {
    std::cerr << "ComputeRecoveryFileCount for 127 blocks should return 7" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }

  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scLimited,
						       35,
						       40,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 6) {
    std::cerr << "ComputeRecoveryFileCount for 127 blocks should return 7" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }


  recoveryfilecount = 0;
  success = ComputeRecoveryFileCount(0,
					  &recoveryfilecount,
						       scLimited,
						       35 + 100,
						       40,
						       4);

  if (!success) {
    std::cerr << "ComputeRecoveryFileCount failed test2.1" << std::endl;
    return 1;
  }
  if (recoveryfilecount != 6 + 10) {
    std::cerr << "ComputeRecoveryFileCount for 127 blocks should return 7" << std::endl;
    std::cerr << "   it returned " << recoveryfilecount << std::endl;
    return 1;
  }


  return 0;
}


// A memory limit below 1MB still creates and repairs
int test5() {
  const char *const datafile = "libpar2_test5.data";
  const char *const leftovers[] = {datafile, "libpar2_test5.data.1", "libpar2_test5.par2",
				   "libpar2_test5.vol0+1.par2", "libpar2_test5.vol1+2.par2",
				   "libpar2_test5.vol3+1.par2"};

  // A create never overwrites, so whatever an earlier run left goes first
  for (const char *leftover : leftovers)
    remove(leftover);

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    for (int i = 0; i < 20000; ++i)
      data.put((char)(i * 31 + i / 256));
  }

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(4);
  creator.SetMemoryLimit(1);

  Result result = creator.Create("libpar2_test5");
  if (result != eSuccess) {
    std::cerr << "creating with a one byte memory limit returned " << result << std::endl;
  } else {
    {
      std::fstream data(datafile, std::ios::binary | std::ios::in | std::ios::out);
      data.seekp(5000);
      for (int i = 0; i < 3000; ++i)
	data.put((char)0x5a);
    }

    Par2Verifier verifier("");
    verifier.SetMemoryLimit(1);

    result = verifier.AddPar2File("libpar2_test5.par2");
    if (result == eSuccess)
      result = verifier.Verify();
    if (result == eRepairPossible)
      result = verifier.Repair();
    if (result != eSuccess)
      std::cerr << "repairing with a one byte memory limit returned " << result << std::endl;
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return result == eSuccess ? 0 : 1;
}


// A set which names one file on disk twice says so, rather than racing two
// threads to claim it
int test6() {
  const char *const datafile = "libpar2_test6.data";
  const char *const leftovers[] = {datafile, "libpar2_test6.par2",
				   "libpar2_test6.vol0+1.par2", "libpar2_test6.vol1+2.par2",
				   "libpar2_test6.vol3+1.par2"};

  // A create never overwrites, so whatever an earlier run left goes first
  for (const char *leftover : leftovers)
    remove(leftover);

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    for (int i = 0; i < 20000; ++i)
      data.put((char)(i * 17 + i / 256));
  }

  // Counts the errors, which arrive from the threads doing the work
  class Errors : public Par2Observer
  {
  public:
    Errors(void) : count(0) {}
    void OnError(const Par2Error &) override { ++count; }
    std::atomic<int> count;
  };

  // A Par2Creator drops a name given twice, and the engine behind it does not
  const std::vector<std::string> files(2, datafile);

  int failed = 1;
  Par2SetCreator creator;
  Result result = creator.Process(MemoryLimit(0), "", 0, 0,
				  "libpar2_test6", files, 4096, 0, scVariable, 0, 4);
  if (result != eSuccess) {
    std::cerr << "creating a set naming one file twice returned " << result << std::endl;
  } else {
    Errors errors;
    Par2Verifier verifier("");
    verifier.SetObserver(&errors);

    Par2SetInfo info;
    std::vector<Par2FileInfo> infos;
    Par2Error error;
    if (eSuccess != verifier.AddPar2File("libpar2_test6.par2")
	|| !verifier.GetSetInfo(&info) || info.recoverablefilecount != 2) {
      std::cerr << "the set does not describe the file twice" << std::endl;
    } else if ((result = verifier.Verify()) != eFileIOError) {
      std::cerr << "a set which names one file twice returned " << result << std::endl;
    } else if (!verifier.GetLastError(&error) || error.code != ecDuplicateSourceFile) {
      std::cerr << "the reason is not ecDuplicateSourceFile" << std::endl;
    } else if (!verifier.GetFileInfo(&infos) || infos.empty()
	       || error.filename != infos[0].localfilename) {
      std::cerr << "the error does not name the file both entries point at" << std::endl;
    } else if (errors.count != 1) {
      std::cerr << "the duplicate was reported " << errors.count << " times" << std::endl;
    } else {
      failed = 0;
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}


// A recovery block of the wrong size is left out of the set, and the observer
// is told so
int test7() {
  const char *const datafile = "libpar2_test7.data";
  const char *const shortvolume = "libpar2_test7.vol7+1.par2";
  const char *const leftovers[] = {datafile, "libpar2_test7.par2",
				   "libpar2_test7.vol0+1.par2", shortvolume};

  // A create never overwrites, so whatever an earlier run left goes first
  for (const char *leftover : leftovers)
    remove(leftover);

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    for (int i = 0; i < 20000; ++i)
      data.put((char)(i * 13 + i / 256));
  }

  // Keeps the warnings, which arrive from the threads doing the work
  class Warnings : public Par2Observer
  {
  public:
    void OnWarning(const Par2Warning &warning) override
    {
      std::lock_guard<std::mutex> lock(mutex);
      warnings.push_back(warning);
    }
    std::mutex mutex;
    std::vector<Par2Warning> warnings;
  };

  int failed = 1;

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(1);
  creator.SetRecoveryFileScheme(scUniform, 1);

  Result result = creator.Create("libpar2_test7");
  if (result != eSuccess) {
    std::cerr << "creating the set returned " << result << std::endl;
  } else {
    std::ifstream volume("libpar2_test7.vol0+1.par2", std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(volume)), std::istreambuf_iterator<char>());

    const std::string type((const char*)&recoveryblockpacket_type, sizeof(recoveryblockpacket_type));
    const size_t at = bytes.find(type);

    if (at == std::string::npos || at < offsetof(PACKET_HEADER, type)) {
      std::cerr << "the volume holds no recovery block" << std::endl;
    } else {
      // The same block four bytes short, under an exponent of its own
      const size_t start = at - offsetof(PACKET_HEADER, type);
      const u64 length = ((const PACKET_HEADER*)&bytes[start])->length;

      std::string packet = bytes.substr(start, (size_t)length - 4);
      RECOVERYBLOCKPACKET *block = (RECOVERYBLOCKPACKET*)&packet[0];
      block->header.length = length - 4;
      block->exponent = 7;

      MD5Context context;
      context.Update(&packet[offsetof(PACKET_HEADER, setid)], packet.size() - offsetof(PACKET_HEADER, setid));
      context.Final(block->header.hash);

      std::ofstream(shortvolume, std::ofstream::out | std::ofstream::binary) << packet;

      Warnings observer;
      Par2Verifier verifier("");
      verifier.SetObserver(&observer);

      Par2SetInfo info;
      if (eSuccess != verifier.AddPar2File("libpar2_test7.par2") || !verifier.GetSetInfo(&info)) {
	std::cerr << "the set could not be read" << std::endl;
      } else if (info.recoveryblockcount != 1) {
	std::cerr << "the set has " << info.recoveryblockcount << " recovery blocks" << std::endl;
      } else if (observer.warnings.size() != 1 || observer.warnings[0].code != wcPacketDiscarded
		 || observer.warnings[0].message.find("exponent 7") == std::string::npos) {
	std::cerr << "the short block was not reported as discarded" << std::endl;
      } else {
	failed = 0;
      }
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}


// A PAR2 file read alone leaves the volumes beside it unread until they are
// asked for
int test8() {
  const char *const datafile = "libpar2_test8.data";
  const char *const leftovers[] = {datafile, "libpar2_test8.par2",
				   "libpar2_test8.vol0+1.par2", "libpar2_test8.vol1+2.par2"};

  // A create never overwrites, so whatever an earlier run left goes first
  for (const char *leftover : leftovers)
    remove(leftover);

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    for (int i = 0; i < 20000; ++i)
      data.put((char)(i * 11 + i / 256));
  }

  // Counts the PAR2 files read
  class Loads : public Par2Observer
  {
  public:
    Loads(void) : count(0) {}
    void OnFile(Phase phase, const std::string &) override { if (phase == phLoading) ++count; }
    std::atomic<int> count;
  };

  int failed = 1;

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(3);
  creator.SetRecoveryFileScheme(scVariable, 2);

  Result result = creator.Create("libpar2_test8");
  if (result != eSuccess) {
    std::cerr << "creating the set returned " << result << std::endl;
  } else {
    Loads loads;
    Par2Verifier verifier("");
    verifier.SetObserver(&loads);

    Par2SetInfo info;
    if (eSuccess != verifier.AddPar2File("libpar2_test8.vol1+2.par2", false)
	|| !verifier.GetSetInfo(&info)) {
      std::cerr << "the volume read alone does not describe the set" << std::endl;
    } else if (loads.count != 1 || info.recoveryblockcount != 2) {
      std::cerr << "reading one volume read " << loads.count << " files and "
		<< info.recoveryblockcount << " recovery blocks" << std::endl;
    } else if (eSuccess != verifier.AddPar2File("libpar2_test8.vol1+2.par2", false) || loads.count != 1) {
      std::cerr << "reading the volume alone again read " << loads.count << " files" << std::endl;
    } else if (eSuccess != verifier.AddPar2File("libpar2_test8.vol1+2.par2")
	       || !verifier.GetSetInfo(&info)) {
      std::cerr << "the volumes beside it could not be read" << std::endl;
    } else if (loads.count != 3 || info.recoveryblockcount != 3) {
      std::cerr << "asking for the volumes read " << loads.count << " files and "
		<< info.recoveryblockcount << " recovery blocks" << std::endl;
    } else {
      failed = 0;
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}


// The file id of each file description packet of a PAR2 file
static std::vector<MD5Hash> DescribedFileIds(const char *par2file) {
  std::ifstream file(par2file, std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

  std::vector<MD5Hash> fileids;
  for (size_t offset = 0; offset + sizeof(PACKET_HEADER) <= bytes.size(); ) {
    const PACKET_HEADER *header = (const PACKET_HEADER*)&bytes[offset];
    if (header->type == filedescriptionpacket_type)
      fileids.push_back(((const FILEDESCRIPTIONPACKET*)header)->fileid);
    offset += (size_t)header->length;
  }
  return fileids;
}

// The unicode filename packets of a PAR2 file, as the file id and the name
// each gives
static std::vector<std::pair<MD5Hash, std::string> > UnicodeNames(const char *par2file) {
  std::ifstream file(par2file, std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

  std::vector<std::pair<MD5Hash, std::string> > names;
  for (size_t offset = 0; offset + sizeof(PACKET_HEADER) <= bytes.size(); ) {
    const PACKET_HEADER *header = (const PACKET_HEADER*)&bytes[offset];
    if (header->type == unicodefilenamepacket_type) {
      const UNICODEFILENAMEPACKET *packet = (const UNICODEFILENAMEPACKET*)header;
      size_t count = ((size_t)header->length - sizeof(UNICODEFILENAMEPACKET)) / 2;
      while (count > 0 && packet->name[2*count-2] == 0 && packet->name[2*count-1] == 0)
        --count;
      std::string name;
      UnicodeFilenamePacket::Utf16ToUtf8(packet->name, count, name);
      names.push_back(std::make_pair(packet->fileid, name));
    }
    offset += (size_t)header->length;
  }
  return names;
}

// A create gives a name which is not plain ASCII in a unicode filename packet
// too, and only such a name
int test9() {
  const std::string unicodedata = "libpar2_test9_caf\xc3\xa9_\xf0\x9f\x98\x80.data";
  const char *const asciidata = "libpar2_test9.data";
  const char *const leftovers[] = {"libpar2_test9u.par2", "libpar2_test9u.vol0+1.par2",
                                   "libpar2_test9a.par2", "libpar2_test9a.vol0+1.par2"};

  // DiskFile takes the names in UTF-8 on every system
  auto removeleftovers = [&]() {
    for (const char *leftover : leftovers)
      remove(leftover);
    for (const std::string &name : {unicodedata, std::string(asciidata)}) {
      DiskFile file;
      if (file.Open(name)) {
        file.Close();
        file.Delete();
      }
    }
  };

  removeleftovers();

  for (const std::string &name : {unicodedata, std::string(asciidata)}) {
    std::string data;
    for (int i = 0; i < 20000; ++i)
      data += (char)(i * 7 + i / 256);
    DiskFile file;
    if (!file.Create(name, data.size()) || !file.Write(0, data.data(), data.size())) {
      std::cerr << "could not write " << name << std::endl;
      return 1;
    }
  }

  int failed = 1;

  Par2Creator unicodecreator("");
  unicodecreator.SetSourceFiles(std::vector<std::string>(1, unicodedata));
  unicodecreator.SetBlockSize(4096);
  unicodecreator.SetRecoveryBlockCount(1);

  Par2Creator asciicreator("");
  asciicreator.SetSourceFiles(std::vector<std::string>(1, asciidata));
  asciicreator.SetBlockSize(4096);
  asciicreator.SetRecoveryBlockCount(1);

  if (unicodecreator.Create("libpar2_test9u") != eSuccess
      || asciicreator.Create("libpar2_test9a") != eSuccess) {
    std::cerr << "creating the sets failed" << std::endl;
  } else {
    const std::vector<std::pair<MD5Hash, std::string> > unicode = UnicodeNames("libpar2_test9u.par2");

    Par2Verifier verifier("");
    std::vector<Par2FileInfo> files;

    if (unicode.size() != 1 || unicode[0].second != unicodedata) {
      std::cerr << "the set does not give the name in one unicode filename packet" << std::endl;
    } else if (DescribedFileIds("libpar2_test9u.par2") != std::vector<MD5Hash>(1, unicode[0].first)) {
      std::cerr << "the unicode filename packet is not for the file described" << std::endl;
    } else if (!UnicodeNames("libpar2_test9a.par2").empty()) {
      std::cerr << "a set of a plain ASCII name has a unicode filename packet" << std::endl;
    } else if (verifier.AddPar2File("libpar2_test9u.par2") != eSuccess
               || !verifier.GetFileInfo(&files) || files.size() != 1
               || files[0].filename != unicodedata) {
      std::cerr << "the set does not describe the file by its name" << std::endl;
    } else if (verifier.Verify() != eSuccess) {
      std::cerr << "the file is not found under its name" << std::endl;
    } else {
      failed = 0;
    }
  }

  removeleftovers();

  return failed;
}


static void RemoveTestDirectory(const std::string &path) {
#ifdef _WIN32
  std::wstring wpath;
  if (utf8::Utf8ToWide(path, wpath))
    ::RemoveDirectoryW(wpath.c_str());
#else
  rmdir(path.c_str());
#endif
}

// A complete copy outside the base path is copied into place, and left where
// it is
int test10() {
  const std::string inside = "runlibpar2_test10_a";
  const std::string outside = "runlibpar2_test10_b";
  const std::string datafile = inside + PATHSEP "file.data";
  const std::string copy = outside + PATHSEP "file.data";
  const std::string leftovers[] = {datafile, copy, inside + PATHSEP "file.par2",
				   inside + PATHSEP "file.vol0+1.par2"};

  // A create never overwrites, so whatever an earlier run left goes first
  for (const std::string &leftover : leftovers)
    remove(leftover.c_str());

  std::string content;
  for (int i = 0; i < 20000; ++i)
    content.push_back((char)(i * 13 + i / 256));

  DiskFile directories(0);
  directories.CreateParentDirectory(datafile);
  directories.CreateParentDirectory(copy);
  {
    std::ofstream data(datafile.c_str(), std::ofstream::out | std::ofstream::binary);
    data << content;
  }

  int failed = 1;

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(1);

  Result result = creator.Create(inside + PATHSEP "file");
  if (result != eSuccess) {
    std::cerr << "creating the set returned " << result << std::endl;
  } else if (0 != rename(datafile.c_str(), copy.c_str())) {
    std::cerr << "the file could not be moved out of the base path" << std::endl;
  } else {
    Par2Verifier verifier("");

    if (eSuccess != (result = verifier.AddPar2File(inside + PATHSEP "file.par2"))) {
      std::cerr << "reading the set returned " << result << std::endl;
    } else if (eRepairPossible != (result = verifier.Verify(std::vector<std::string>(1, copy)))) {
      std::cerr << "verifying with the copy outside the base path returned " << result << std::endl;
    } else if (eSuccess != (result = verifier.Repair())) {
      std::cerr << "repairing from the copy outside the base path returned " << result << std::endl;
    } else {
      std::ifstream repaired(datafile.c_str(), std::ifstream::in | std::ifstream::binary);
      std::ifstream left(copy.c_str(), std::ifstream::in | std::ifstream::binary);
      const std::string repairedcontent((std::istreambuf_iterator<char>(repaired)), std::istreambuf_iterator<char>());
      const std::string leftcontent((std::istreambuf_iterator<char>(left)), std::istreambuf_iterator<char>());

      if (repairedcontent != content) {
	std::cerr << "the file in the base path was not rebuilt" << std::endl;
      } else if (leftcontent != content) {
	std::cerr << "the copy outside the base path was moved" << std::endl;
      } else {
	failed = 0;
      }
    }
  }

  for (const std::string &leftover : leftovers)
    remove(leftover.c_str());
  RemoveTestDirectory(inside);
  RemoveTestDirectory(outside);

  return failed;
}

// A hasher which counts the blocks it is asked to check, and while reject is
// set says none of them match
class CountingHasher : public ReferenceHasher
{
public:
  explicit CountingHasher(std::atomic<u32> *_checked, std::atomic<bool> *_reject = 0)
    : checked(_checked), reject(_reject) {}

  void CheckBlocks(const void *data, u32 count, size_t filelength,
                   const void *expected, char *matched) override
  {
    *checked += count;
    ReferenceHasher::CheckBlocks(data, count, filelength, expected, matched);
    if (reject && *reject)
      memset(matched, 0, count);
  }

private:
  std::atomic<u32> *checked;
  std::atomic<bool> *reject;
};

// A file repaired in place is verified by reading back only the blocks the
// repair wrote, and one which does not check out fails the repair
int test11() {
  const char *const datafile = "libpar2_test11.data";
  const char *const leftovers[] = {datafile, "libpar2_test11.data.1", "libpar2_test11.par2",
                                   "libpar2_test11.vol0+1.par2", "libpar2_test11.vol1+2.par2",
                                   "libpar2_test11.vol3+1.par2"};

  for (const char *leftover : leftovers)
    remove(leftover);

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    for (int i = 0; i < 20 * 4096; ++i)
      data.put((char)(i * 31 + i / 256 + i / 4099));
  }

  int failed = 0;

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(4);

  class Written : public Par2Observer
  {
  public:
    void OnFileDone(Phase phase, const Par2FileResult &result) override
    {
      if (phase == phWriting)
        files.push_back(result);
    }
    std::vector<Par2FileResult> files;
  };

  Result result = creator.Create("libpar2_test11");
  if (result != eSuccess) {
    std::cerr << "creating returned " << result << std::endl;
    failed = 1;
  }

  for (int reject = 0; reject < 2 && !failed; ++reject) {
    {
      std::fstream data(datafile, std::ios::binary | std::ios::in | std::ios::out);
      data.seekg(5 * 4096 + 100);
      const char byte = (char)data.get();
      data.seekp(5 * 4096 + 100);
      data.put((char)(byte ^ 0xff));
    }

    std::atomic<u32> checked(0);
    std::atomic<bool> rejecting(false);

    Backends backends;
    backends.hasher = [&checked, &rejecting](const HasherConfig &) {
      return std::unique_ptr<Hasher>(new CountingHasher(&checked, &rejecting));
    };

    Written written;
    Par2Verifier verifier("", backends);
    verifier.SetInPlaceRepair(true);
    verifier.SetThreadCounts(2, 1);
    verifier.SetObserver(&written);

    result = verifier.AddPar2File("libpar2_test11.par2");
    if (result == eSuccess)
      result = verifier.Verify();

    if (result != eRepairPossible) {
      std::cerr << "verifying the damaged file returned " << result << std::endl;
      failed = 1;
      break;
    }

    checked = 0;
    rejecting = reject != 0;

    result = verifier.Repair();
    if (result != (reject ? eRepairFailed : eSuccess)) {
      std::cerr << "repairing in place " << (reject ? "with a block which does not check out " : "")
                << "returned " << result << std::endl;
      failed = 1;
    } else if (checked != 1) {
      std::cerr << "verifying the repair checked " << checked << " blocks rather than 1" << std::endl;
      failed = 1;
    } else if (written.files.size() != 1 || written.files[0].blocksfound != 1) {
      std::cerr << "the repair did not report 1 block written" << std::endl;
      failed = 1;
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}

// A file only partly vouched for is whole when the rest of its blocks are found
// where they belong, and still damaged when one of them is not
int test12() {
  const char *const datafile = "libpar2_test12.data";
  const char *const leftovers[] = {datafile, "libpar2_test12.data.1", "libpar2_test12.par2",
                                   "libpar2_test12.vol0+1.par2", "libpar2_test12.vol1+2.par2",
                                   "libpar2_test12.vol3+1.par2"};

  for (const char *leftover : leftovers)
    remove(leftover);

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    for (int i = 0; i < 20 * 4096; ++i)
      data.put((char)(i * 31 + i / 256 + i / 4099));
  }

  int failed = 0;

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(4);

  Result result = creator.Create("libpar2_test12");
  if (result != eSuccess) {
    std::cerr << "creating returned " << result << std::endl;
    failed = 1;
  } else {
    std::vector<KnownBlock> firsthalf(20, kbUnknown);
    for (int block = 0; block < 10; ++block)
      firsthalf[block] = kbPresent;

    Par2Verifier verifier("");
    result = verifier.AddPar2File("libpar2_test12.par2");
    if (result == eSuccess && verifier.SetKnownBlocks(datafile, firsthalf))
      result = verifier.Verify();
    if (result != eSuccess) {
      std::cerr << "verifying an intact file vouched for in part returned " << result << std::endl;
      failed = 1;
    }

    {
      std::fstream data(datafile, std::ios::binary | std::ios::in | std::ios::out);
      data.seekp(15 * 4096 + 100);
      for (int i = 0; i < 4; ++i)
        data.put((char)0x5a);
    }

    Par2Verifier damaged("");
    result = damaged.AddPar2File("libpar2_test12.par2");
    if (result == eSuccess && damaged.SetKnownBlocks(datafile, firsthalf))
      result = damaged.Verify();
    if (result != eRepairPossible) {
      std::cerr << "verifying a damaged file vouched for in part returned " << result << std::endl;
      failed = 1;
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}

// A block said to be missing is not looked for, so it is rebuilt even though
// the file holds it intact
int test13() {
  const char *const datafile = "libpar2_test13.data";
  const char *const leftovers[] = {datafile, "libpar2_test13.data.1", "libpar2_test13.par2",
                                   "libpar2_test13.vol0+1.par2", "libpar2_test13.vol1+2.par2",
                                   "libpar2_test13.vol3+1.par2"};

  for (const char *leftover : leftovers)
    remove(leftover);

  std::vector<char> original;
  for (int i = 0; i < 20 * 4096; ++i)
    original.push_back((char)(i * 31 + i / 256 + i / 4099));

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    data.write(original.data(), original.size());
  }

  int failed = 0;

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(4);

  Result result = creator.Create("libpar2_test13");
  if (result != eSuccess) {
    std::cerr << "creating returned " << result << std::endl;
    failed = 1;
  } else {
    std::vector<KnownBlock> blocks(20, kbPresent);
    blocks[15] = kbMissing;

    Par2Verifier verifier("");
    result = verifier.AddPar2File("libpar2_test13.par2");
    if (result == eSuccess && verifier.SetKnownBlocks(datafile, blocks))
      result = verifier.Verify();

    Par2VerifyResult verified;
    if (result != eRepairPossible || !verifier.GetVerifyResult(&verified) || verified.missingblockcount != 1) {
      std::cerr << "verifying with a block said to be missing returned " << result << std::endl;
      failed = 1;
    } else {
      result = verifier.Repair();
      std::ifstream data(datafile, std::ifstream::in | std::ifstream::binary);
      std::vector<char> repaired((std::istreambuf_iterator<char>(data)), std::istreambuf_iterator<char>());
      if (result != eSuccess || repaired != original) {
        std::cerr << "repairing the block said to be missing returned " << result << std::endl;
        failed = 1;
      }
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}

// A file with every block unknown is searched as a whole, and with the whole
// file hash asked for it is still found intact
int test14() {
  const char *const datafile = "libpar2_test14.data";
  const char *const leftovers[] = {datafile, "libpar2_test14.par2",
                                   "libpar2_test14.vol0+1.par2", "libpar2_test14.vol1+2.par2",
                                   "libpar2_test14.vol3+1.par2"};

  for (const char *leftover : leftovers)
    remove(leftover);

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    for (int i = 0; i < 20 * 4096; ++i)
      data.put((char)(i * 31 + i / 256 + i / 4099));
  }

  int failed = 0;

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(4);

  Result result = creator.Create("libpar2_test14");
  if (result != eSuccess) {
    std::cerr << "creating returned " << result << std::endl;
    failed = 1;
  } else {
    Par2Verifier verifier("");
    verifier.SetFullHash(true);
    result = verifier.AddPar2File("libpar2_test14.par2");
    if (result == eSuccess && verifier.SetKnownBlocks(datafile, std::vector<KnownBlock>(20, kbUnknown)))
      result = verifier.Verify();
    if (result != eSuccess) {
      std::cerr << "verifying an intact file with every block unknown returned " << result << std::endl;
      failed = 1;
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}

// The search for a block not known stops at a block said to be missing, which
// is rebuilt even though the file holds it intact, while the blocks not known
// on either side of it are searched for as usual
int test15() {
  const char *const datafile = "libpar2_test15.data";
  const char *const leftovers[] = {datafile, "libpar2_test15.data.1", "libpar2_test15.par2",
                                   "libpar2_test15.vol0+1.par2", "libpar2_test15.vol1+2.par2",
                                   "libpar2_test15.vol3+1.par2"};

  for (const char *leftover : leftovers)
    remove(leftover);

  std::vector<char> original;
  for (int i = 0; i < 20 * 4096; ++i)
    original.push_back((char)(i * 31 + i / 256 + i / 4099));

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    data.write(original.data(), original.size());
  }

  int failed = 0;

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(4);

  Result result = creator.Create("libpar2_test15");
  if (result != eSuccess) {
    std::cerr << "creating returned " << result << std::endl;
    failed = 1;
  } else {
    {
      std::fstream data(datafile, std::ios::binary | std::ios::in | std::ios::out);
      data.seekp(10 * 4096 + 100);
      for (int i = 0; i < 4; ++i)
        data.put((char)0x5a);
    }

    std::vector<KnownBlock> blocks(20, kbPresent);
    blocks[10] = kbUnknown;
    blocks[11] = kbMissing;
    blocks[12] = kbUnknown;

    Par2Verifier verifier("");
    result = verifier.AddPar2File("libpar2_test15.par2");
    if (result == eSuccess && verifier.SetKnownBlocks(datafile, blocks))
      result = verifier.Verify();

    Par2VerifyResult verified;
    if (result != eRepairPossible || !verifier.GetVerifyResult(&verified) || verified.missingblockcount != 2) {
      std::cerr << "verifying with a block said to be missing between blocks not known returned " << result
                << std::endl;
      failed = 1;
    } else {
      result = verifier.Repair();
      std::ifstream data(datafile, std::ifstream::in | std::ifstream::binary);
      std::vector<char> repaired((std::istreambuf_iterator<char>(data)), std::istreambuf_iterator<char>());
      if (result != eSuccess || repaired != original) {
        std::cerr << "repairing around the block said to be missing returned " << result << std::endl;
        failed = 1;
      }
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}

// Recovery blocks 0 and 21845 cannot rebuild source blocks 0 and 2 together,
// whose bases 2^1 and 2^4 have the same power 21845
int test16() {
  const char *const datafile = "libpar2_test16.data";
  const char *const leftovers[] = {datafile, "libpar2_test16.data.1", "libpar2_test16.par2",
                                   "libpar2_test16.vol0+1.par2", "libpar2_test16.vol21845+1.par2"};

  for (const char *leftover : leftovers)
    remove(leftover);

  std::vector<char> original;
  for (int i = 0; i < 3 * 4096; ++i)
    original.push_back((char)(i * 31 + i / 256 + i / 4099));

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    data.write(original.data(), original.size());
  }

  int failed = 0;

  Result result = eSuccess;
  for (u32 firstblock : {0u, 21845u}) {
    Par2Creator creator("");
    creator.SetSourceFiles(std::vector<std::string>(1, datafile));
    creator.SetBlockSize(4096);
    creator.SetRecoveryBlockCount(1);
    creator.SetFirstRecoveryBlock(firstblock);

    remove("libpar2_test16.par2");
    if (result == eSuccess)
      result = creator.Create("libpar2_test16");
  }

  if (result != eSuccess) {
    std::cerr << "creating returned " << result << std::endl;
    failed = 1;
  } else {
    std::vector<KnownBlock> blocks(3, kbPresent);
    blocks[0] = kbMissing;
    blocks[2] = kbMissing;

    Par2Verifier verifier("");
    result = verifier.AddPar2File("libpar2_test16.par2");
    if (result == eSuccess && verifier.SetKnownBlocks(datafile, blocks))
      result = verifier.Verify();

    Par2VerifyResult verified;
    if (result != eRepairPossible || !verifier.GetVerifyResult(&verified) ||
        verified.missingblockcount != 2 || verified.recoveryblockcount != 2) {
      std::cerr << "verifying with two blocks said to be missing returned " << result << std::endl;
      failed = 1;
    } else {
      result = verifier.Repair();
      Par2Error error;
      if (result != eRepairNotPossible || !verifier.GetLastError(&error) || error.code != ecRecoveryUnsolvable) {
        std::cerr << "repairing with recovery blocks that cannot rebuild the missing ones returned " << result
                  << std::endl;
        failed = 1;
      }
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}

// A third recovery block stands in for one of recovery blocks 0 and 21845,
// which cannot rebuild source blocks 0 and 2 together
int test17() {
  const char *const datafile = "libpar2_test17.data";
  const char *const leftovers[] = {datafile, "libpar2_test17.data.1", "libpar2_test17.par2",
                                   "libpar2_test17.vol0+1.par2", "libpar2_test17.vol21845+1.par2",
                                   "libpar2_test17.vol21846+1.par2"};

  for (const char *leftover : leftovers)
    remove(leftover);

  std::vector<char> original;
  for (int i = 0; i < 3 * 4096; ++i)
    original.push_back((char)(i * 31 + i / 256 + i / 4099));

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    data.write(original.data(), original.size());
  }

  int failed = 0;

  Result result = eSuccess;
  for (u32 firstblock : {0u, 21845u}) {
    Par2Creator creator("");
    creator.SetSourceFiles(std::vector<std::string>(1, datafile));
    creator.SetBlockSize(4096);
    creator.SetRecoveryBlockCount(firstblock == 0 ? 1 : 2);
    creator.SetFirstRecoveryBlock(firstblock);

    remove("libpar2_test17.par2");
    if (result == eSuccess)
      result = creator.Create("libpar2_test17");
  }

  if (result != eSuccess) {
    std::cerr << "creating returned " << result << std::endl;
    failed = 1;
  } else {
    std::vector<KnownBlock> blocks(3, kbPresent);
    blocks[0] = kbMissing;
    blocks[2] = kbMissing;

    Par2Verifier verifier("");
    result = verifier.AddPar2File("libpar2_test17.par2");
    if (result == eSuccess && verifier.SetKnownBlocks(datafile, blocks))
      result = verifier.Verify();

    Par2VerifyResult verified;
    if (result != eRepairPossible || !verifier.GetVerifyResult(&verified) ||
        verified.missingblockcount != 2 || verified.recoveryblockcount != 3) {
      std::cerr << "verifying with two blocks said to be missing returned " << result << std::endl;
      failed = 1;
    } else {
      result = verifier.Repair();
      if (result != eSuccess) {
        std::cerr << "repairing with a spare recovery block returned " << result << std::endl;
        failed = 1;
      } else {
        std::ifstream data(datafile, std::ifstream::in | std::ifstream::binary);
        std::vector<char> repaired((std::istreambuf_iterator<char>(data)), std::istreambuf_iterator<char>());
        if (repaired != original) {
          std::cerr << "the repaired file does not match the original" << std::endl;
          failed = 1;
        }
      }
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}

// Extra files are searched only when the recovery blocks fall short or a file has nothing found
int test18() {
  const std::string dir = "runlibpar2_test18";
  const std::string datafile = dir + PATHSEP "file.data";
  const std::string extra = dir + PATHSEP "other.data";
  const std::string leftovers[] = {datafile, extra, dir + PATHSEP "file.par2",
                                   dir + PATHSEP "file.vol0+1.par2", dir + PATHSEP "file.vol1+1.par2"};

  for (const std::string &leftover : leftovers)
    remove(leftover.c_str());

  std::string content;
  for (int i = 0; i < 20000; ++i)
    content.push_back((char)(i * 13 + i / 256));

  DiskFile directories(0);
  directories.CreateParentDirectory(datafile);
  {
    std::ofstream data(datafile.c_str(), std::ofstream::out | std::ofstream::binary);
    data << content;
  }

  // The extra file holds every block shifted by one byte
  auto damage = [&](int blocks) {
    std::string damaged = content;
    for (int b = 0; b < blocks; ++b)
      damaged[b * 4096] ^= 1;
    std::ofstream data(datafile.c_str(), std::ofstream::out | std::ofstream::binary);
    data << damaged;
    std::ofstream copy(extra.c_str(), std::ofstream::out | std::ofstream::binary);
    copy << "x" << content;
  };

  // Returns the blocks found, or -1 when the verify did not match the expectation
  auto check = [&](int damaged, Result expected, bool skipped) {
    damage(damaged);
    Par2Verifier verifier("");
    Par2VerifyResult verified;
    Result result;
    if (eSuccess != (result = verifier.AddPar2File(dir + PATHSEP "file.par2"))
        || expected != (result = verifier.Verify(std::vector<std::string>(1, extra)))
        || !verifier.GetVerifyResult(&verified) || verified.extrafilesskipped != skipped) {
      std::cerr << "damaged " << damaged << ": verify returned " << result << std::endl;
      return -1;
    }
    return (int)verified.availableblockcount;
  };

  int failed = 1;

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(2);

  Result result = creator.Create(dir + PATHSEP "file");
  if (result != eSuccess) {
    std::cerr << "creating the set returned " << result << std::endl;
  } else if (check(1, eRepairPossible, true) != 4) {
    std::cerr << "the extra file was searched for one bad block" << std::endl;
  } else if (check(3, eRepairPossible, false) != 5) {
    std::cerr << "the extra file was not searched with too few recovery blocks" << std::endl;
  } else {
    damage(1);
    Par2Verifier verifier("");
    Par2VerifyResult verified;
    if (eSuccess != (result = verifier.AddPar2File(dir + PATHSEP "file.par2"))
        || eRepairPossible != (result = verifier.Verify(std::vector<std::string>(1, extra)))
        || !verifier.GetVerifyResult(&verified)) {
      std::cerr << "verifying with one bad block returned " << result << std::endl;
    } else if (!verified.extrafilesskipped) {
      std::cerr << "the extra file was searched for one bad block" << std::endl;
    } else if (eRepairPossible != (result = verifier.VerifyFile(datafile))
        || !verifier.GetVerifyResult(&verified)) {
      std::cerr << "verifying the file again returned " << result << std::endl;
    } else if (verified.extrafilesskipped) {
      std::cerr << "a VerifyFile after the Verify still reports the extra files skipped" << std::endl;
    } else {
      std::vector<std::string> unscannable;
      unscannable.push_back(datafile);
      unscannable.push_back(dir + PATHSEP "missing.data");
      Par2Verifier again("");
      if (eSuccess != (result = again.AddPar2File(dir + PATHSEP "file.par2"))
          || eRepairPossible != (result = again.Verify(unscannable))
          || !again.GetVerifyResult(&verified)) {
        std::cerr << "verifying with the set's own file as extra returned " << result << std::endl;
      } else if (verified.extrafilesskipped) {
        std::cerr << "the set's own file and a missing file were reported as extra files skipped" << std::endl;
      } else {
        failed = 0;
      }
    }
  }

  for (const std::string &leftover : leftovers)
    remove(leftover.c_str());
  RemoveTestDirectory(dir);

  return failed;
}

// Extra files are searched for a missing file even when one of its blocks is
// found in another file of the set
int test19() {
  const std::string dir = "runlibpar2_test19";
  const std::string first = dir + PATHSEP "first.data";
  const std::string second = dir + PATHSEP "second.data";
  const std::string renamed = dir + PATHSEP "renamed.bin";
  const std::string leftovers[] = {first, second, renamed, dir + PATHSEP "set.par2",
                                   dir + PATHSEP "set.vol0+1.par2", dir + PATHSEP "set.vol1+2.par2"};

  for (const std::string &leftover : leftovers)
    remove(leftover.c_str());

  std::string firstcontent, secondcontent;
  for (int i = 0; i < 8192; ++i)
    firstcontent.push_back((char)(i * 7 + i / 256));
  for (int i = 0; i < 12288; ++i)
    secondcontent.push_back((char)(i * 11 + i / 256 + 1));

  DiskFile directories(0);
  directories.CreateParentDirectory(first);
  auto write = [](const std::string &name, const std::string &content) {
    std::ofstream data(name.c_str(), std::ofstream::out | std::ofstream::binary);
    data << content;
  };
  write(first, firstcontent);
  write(second, secondcontent);

  int failed = 1;

  Par2Creator creator("");
  std::vector<std::string> sources;
  sources.push_back(first);
  sources.push_back(second);
  creator.SetSourceFiles(sources);
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(3);

  Result result = creator.Create(dir + PATHSEP "set");
  if (result != eSuccess) {
    std::cerr << "creating the set returned " << result << std::endl;
  } else {
    // The first file's first block holds the second file's middle block
    write(first, secondcontent.substr(4096, 4096) + firstcontent.substr(4096));
    rename(second.c_str(), renamed.c_str());

    Par2Verifier verifier("");
    Par2VerifyResult verified;
    if (eSuccess != (result = verifier.AddPar2File(dir + PATHSEP "set.par2"))
        || eRepairPossible != (result = verifier.Verify(std::vector<std::string>(1, renamed)))
        || !verifier.GetVerifyResult(&verified)) {
      std::cerr << "verifying the renamed file returned " << result << std::endl;
    } else if (verified.extrafilesskipped || 1 != verified.renamedfilecount) {
      std::cerr << "the renamed file was not found among the extra files" << std::endl;
    } else {
      failed = 0;
    }
  }

  for (const std::string &leftover : leftovers)
    remove(leftover.c_str());
  RemoveTestDirectory(dir);

  return failed;
}

// The volumes of a set are read several at once, and are still added to it,
// and reported, one file at a time in the order they are listed
int test20() {
  const char *const datafile = "libpar2_test20.data";
  const char *const leftovers[] = {datafile, "libpar2_test20.par2",
                                   "libpar2_test20.vol0+2.par2", "libpar2_test20.vol2+2.par2",
                                   "libpar2_test20.vol4+2.par2", "libpar2_test20.vol6+2.par2"};

  for (const char *leftover : leftovers)
    remove(leftover);

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    for (int i = 0; i < 20 * 4096; ++i)
      data.put((char)(i * 13 + i / 256 + i / 4099));
  }

  // Records the loading of each file, in the order it is reported
  class Loads : public Par2Observer
  {
  public:
    void OnFile(Phase phase, const std::string &filename) override
    {
      if (phase == phLoading)
      {
        std::lock_guard<std::mutex> lock(mutex);
        events.push_back("start " + filename);
      }
    }
    void OnFileDone(Phase phase, const Par2FileResult &result) override
    {
      if (phase == phLoading)
      {
        std::lock_guard<std::mutex> lock(mutex);
        events.push_back("done " + result.filename);
        blocks += result.blocksfound;
      }
    }
    std::mutex mutex;
    std::vector<std::string> events;
    u32 blocks = 0;
  };

  int failed = 0;

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(8);
  creator.SetRecoveryFileScheme(scUniform, 4);

  Result result = creator.Create("libpar2_test20");
  if (result != eSuccess) {
    std::cerr << "creating the set returned " << result << std::endl;
    failed = 1;
  }

  // Padding makes this volume much slower to read than the others
  {
    std::ofstream pad("libpar2_test20.vol0+2.par2", std::ofstream::out | std::ofstream::binary | std::ofstream::app);
    pad << std::string(8 * 1048576, '\0');
  }

  std::vector<std::string> serial;
  for (u32 threads = 1; threads <= 4 && !failed; threads *= 4) {
    Loads loads;
    Par2Verifier verifier("");
    verifier.SetThreadCounts(threads, threads);
    verifier.SetObserver(&loads);

    Par2SetInfo info;
    result = verifier.AddPar2File("libpar2_test20.par2");
    if (result != eSuccess || !verifier.GetSetInfo(&info)) {
      std::cerr << "loading at " << threads << " threads returned " << result << std::endl;
      failed = 1;
      break;
    }

    if (info.recoveryblockcount != 8 || loads.blocks != 8) {
      std::cerr << "loading at " << threads << " threads found " << info.recoveryblockcount
                << " recovery blocks, and reported " << loads.blocks << std::endl;
      failed = 1;
    }

    // Each file is reported whole before the next, the index file first, and
    // the volumes in the order the directory lists them
    if (threads == 1)
      serial = loads.events;
    if (loads.events != serial) {
      std::cerr << "loading at " << threads << " threads reported the files in another order" << std::endl;
      failed = 1;
    } else if (loads.events.size() != 10) {
      std::cerr << "loading reported " << loads.events.size() << " events rather than 10" << std::endl;
      failed = 1;
    } else if (loads.events[0].find("libpar2_test20.par2") == std::string::npos) {
      std::cerr << "loading reported " << loads.events[0] << " first" << std::endl;
      failed = 1;
    } else {
      for (size_t i = 0; i < loads.events.size(); i += 2) {
        if (loads.events[i].compare(0, 6, "start ") != 0
            || loads.events[i + 1] != "done " + loads.events[i].substr(6)) {
          std::cerr << "loading reported " << loads.events[i] << " then " << loads.events[i + 1] << std::endl;
          failed = 1;
        }
      }
    }

    if (!failed && verifier.Verify() != eSuccess) {
      std::cerr << "verifying after loading at " << threads << " threads failed" << std::endl;
      failed = 1;
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}

// Counts the bytes of the streams it hashes, and breaks each hash when asked to
class CountingMD5Stream : public ReferenceMD5Stream
{
public:
  CountingMD5Stream(std::atomic<u64> *_bytes, bool _corrupt) : bytes(_bytes), corrupt(_corrupt) {}
  void Update(const void *data, size_t length) override
  {
    *bytes += length;
    ReferenceMD5Stream::Update(data, length);
  }
  void Final(void *out) override
  {
    ReferenceMD5Stream::Final(out);
    if (corrupt)
      ((u8*)out)[0] ^= 1;
  }
private:
  std::atomic<u64> *bytes;
  bool corrupt;
};

// The packets of the PAR2 files are hashed by the MD5 stream the application
// supplies, and those it says do not check out are not used. A factory which
// returns none leaves them to the library.
int test21() {
  const char *const datafile = "libpar2_test21.data";
  const char *const leftovers[] = {datafile, "libpar2_test21.par2",
                                   "libpar2_test21.vol0+2.par2", "libpar2_test21.vol2+2.par2",
                                   "libpar2_test21b.par2",
                                   "libpar2_test21b.vol0+2.par2", "libpar2_test21b.vol2+2.par2"};

  for (const char *leftover : leftovers)
    remove(leftover);

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    for (int i = 0; i < 20 * 4096; ++i)
      data.put((char)(i * 7 + i / 256 + i / 4099));
  }

  int failed = 0;

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(4096);
  creator.SetRecoveryBlockCount(4);
  creator.SetRecoveryFileScheme(scUniform, 2);

  Result result = creator.Create("libpar2_test21");
  if (result != eSuccess) {
    std::cerr << "creating the set returned " << result << std::endl;
    failed = 1;
  }

  enum Stream { counting, corrupting, none };

  for (Stream stream : {counting, corrupting, none}) {
    if (failed)
      break;

    std::atomic<u64> bytes(0);

    Backends backends;
    backends.md5stream = [&bytes, stream]() {
      return stream == none
        ? std::unique_ptr<MD5Stream>()
        : std::unique_ptr<MD5Stream>(new CountingMD5Stream(&bytes, stream == corrupting));
    };

    Par2Verifier verifier("", backends);
    verifier.SetThreadCounts(2, 2);

    Par2SetInfo info;
    result = verifier.AddPar2File("libpar2_test21.par2");
    const bool loaded = result == eSuccess && verifier.GetSetInfo(&info) && info.recoveryblockcount == 4;

    if (stream != none && bytes < 4 * 4096) {
      std::cerr << "the MD5 stream was given " << bytes << " bytes" << std::endl;
      failed = 1;
    } else if (stream != corrupting && !loaded) {
      std::cerr << "loading with MD5 stream " << stream << " returned " << result << std::endl;
      failed = 1;
    } else if (stream == corrupting && (loaded || info.recoveryblockcount != 0)) {
      std::cerr << "packets whose hash does not check out were used" << std::endl;
      failed = 1;
    }
  }

  // The packets of a set being created are hashed by it too
  if (!failed) {
    std::atomic<u64> bytes(0);

    Backends backends;
    backends.md5stream = [&bytes]() {
      return std::unique_ptr<MD5Stream>(new CountingMD5Stream(&bytes, true));
    };

    Par2Creator broken("", backends);
    broken.SetSourceFiles(std::vector<std::string>(1, datafile));
    broken.SetBlockSize(4096);
    broken.SetRecoveryBlockCount(4);
    broken.SetRecoveryFileScheme(scUniform, 2);

    result = broken.Create("libpar2_test21b");

    Par2Verifier verifier("");
    Par2SetInfo info;
    const bool loaded = verifier.AddPar2File("libpar2_test21b.par2") == eSuccess
                     && verifier.GetSetInfo(&info) && info.recoveryblockcount > 0;

    if (result != eSuccess) {
      std::cerr << "creating with the MD5 stream returned " << result << std::endl;
      failed = 1;
    } else if (bytes < 4 * 4096) {
      std::cerr << "the MD5 stream was given " << bytes << " bytes while creating" << std::endl;
      failed = 1;
    } else if (loaded) {
      std::cerr << "packets created with a broken MD5 stream checked out" << std::endl;
      failed = 1;
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}

// Where each recovery packet of a PAR2 file starts
static std::vector<size_t> RecoveryPacketOffsets(const std::vector<char> &file) {
  std::vector<size_t> offsets;
  for (size_t i = 0; i + sizeof(PACKET_HEADER) <= file.size(); ++i) {
    const PACKET_HEADER *header = (const PACKET_HEADER *)&file[i];
    if (header->magic == packet_magic && header->type == recoveryblockpacket_type)
      offsets.push_back(i);
  }
  return offsets;
}

// Damaged packets are passed over the same way whether their hashes are checked
// one at a time, several at once, a few at a time within a small memory limit,
// or through the search's buffer when a packet does not fit in the limit
int test22() {
  const char *const datafile = "libpar2_test22.data";
  const char *const onefile = "libpar2_test22a.vol00+16.par2";
  const char *const eightfile = "libpar2_test22b.vol04+2.par2";
  const char *const leftovers[] = {datafile, "libpar2_test22a.par2", onefile, "libpar2_test22b.par2",
                                   "libpar2_test22b.vol00+2.par2", "libpar2_test22b.vol02+2.par2",
                                   eightfile, "libpar2_test22b.vol06+2.par2",
                                   "libpar2_test22b.vol08+2.par2", "libpar2_test22b.vol10+2.par2",
                                   "libpar2_test22b.vol12+2.par2", "libpar2_test22b.vol14+2.par2"};

  for (const char *leftover : leftovers)
    remove(leftover);

  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    for (int i = 0; i < 20 * 131072; ++i)
      data.put((char)(i * 7 + i / 512));
  }

  int failed = 0;

  // One volume of 16 recovery packets, and the same blocks in eight volumes
  const struct {const char *name; u32 files;} sets[] = {{"libpar2_test22a", 1}, {"libpar2_test22b", 8}};
  for (const auto &set : sets) {
    Par2Creator creator("");
    creator.SetSourceFiles(std::vector<std::string>(1, datafile));
    creator.SetBlockSize(131072);
    creator.SetRecoveryBlockCount(16);
    creator.SetRecoveryFileScheme(scUniform, set.files);

    if (!failed && creator.Create(set.name) != eSuccess) {
      std::cerr << "creating " << set.name << " failed" << std::endl;
      failed = 1;
    }
  }

  std::vector<char> one, eight;
  if (!failed) {
    std::ifstream in(onefile, std::ifstream::binary);
    one.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    std::ifstream in8(eightfile, std::ifstream::binary);
    eight.assign(std::istreambuf_iterator<char>(in8), std::istreambuf_iterator<char>());
  }

  const std::vector<size_t> recovery = RecoveryPacketOffsets(one);
  const std::vector<size_t> recovery8 = RecoveryPacketOffsets(eight);

  if (!failed && (recovery.size() != 16 || recovery8.size() != 2)) {
    std::cerr << "the volumes hold " << recovery.size() << " and " << recovery8.size()
              << " recovery packets rather than 16 and 2" << std::endl;
    failed = 1;
  }

  if (!failed) {
    // A changed body, a length that reaches the packet after next, and a magic
    // with a short length inside a body
    one[recovery[3] + 100] ^= 0xff;

    ((PACKET_HEADER *)&one[recovery[7]])->length = recovery[9] - recovery[7];

    PACKET_HEADER fake = *(const PACKET_HEADER *)&one[recovery[11]];
    fake.length = sizeof(PACKET_HEADER);
    memcpy(&one[recovery[11] + 200], &fake, sizeof(fake));

    eight[recovery8[1] + 100] ^= 0xff;

    std::ofstream out(onefile, std::ofstream::out | std::ofstream::binary | std::ofstream::trunc);
    out.write(one.data(), one.size());
    std::ofstream out8(eightfile, std::ofstream::out | std::ofstream::binary | std::ofstream::trunc);
    out8.write(eight.data(), eight.size());
  }

  // At 1 MiB the volume of the first set spans several windows, and each volume
  // of the second, read eight at once, has less than a packet's room
  const struct {u32 threads; u32 filethreads; size_t memory;} loads[] = {
    {1, 1, 0}, {8, 1, 0}, {8, 1, 1048576}, {8, 8, 1048576}};

  for (const auto &load : loads) {
    for (size_t s = 0; s < 2 && !failed; ++s) {
      const u32 expected = s == 0 ? 13 : 15;

      Par2Verifier verifier("");
      verifier.SetThreadCounts(load.threads, load.filethreads);
      verifier.SetMemoryLimit(load.memory);

      Par2SetInfo info;
      const Result result = verifier.AddPar2File(std::string(sets[s].name) + ".par2");
      if (result != eSuccess || !verifier.GetSetInfo(&info)) {
        std::cerr << "loading " << sets[s].name << " at " << load.threads << " threads returned "
                  << result << std::endl;
        failed = 1;
      } else if (info.recoveryblockcount != expected) {
        std::cerr << "loading " << sets[s].name << " at " << load.threads << " threads, "
                  << load.filethreads << " files and " << load.memory << " bytes found "
                  << info.recoveryblockcount << " recovery blocks rather than " << expected << std::endl;
        failed = 1;
      }
    }
  }

  for (const char *leftover : leftovers)
    remove(leftover);

  return failed;
}

// A file of 8 blocks of 4096 bytes, with three recovery volumes of one block
// each, and the damage reported in three of its blocks, two of them at the same
// offsets within a block
struct RangedSet {
  explicit RangedSet(const std::string &name)
  : name(name)
  , datafile(name + ".data")
  {
    Clean();

    for (int i = 0; i < 8 * 4096; ++i)
      original.push_back((char)(i * 31 + i / 256 + i / 4099));

    {
      std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
      data.write(original.data(), original.size());
    }

    created = eSuccess;
    for (u32 firstblock = 0; firstblock < 3 && created == eSuccess; ++firstblock) {
      Par2Creator creator("");
      creator.SetSourceFiles(std::vector<std::string>(1, datafile));
      creator.SetBlockSize(4096);
      creator.SetRecoveryBlockCount(1);
      creator.SetFirstRecoveryBlock(firstblock);

      remove((name + ".par2").c_str());
      created = creator.Create(name);
    }

    ranges = {{1 * 4096 + 100, 100}, {3 * 4096 + 150, 100}, {5 * 4096 + 3000, 100}};
  }

  ~RangedSet() {Clean();}

  void Clean() {
    for (const std::string &leftover : {datafile, datafile + ".1", name + ".par2", name + ".vol0+1.par2",
                                        name + ".vol1+1.par2", name + ".vol2+1.par2"})
      remove(leftover.c_str());
  }

  // Flip every byte of the ranges
  void Damage(const std::vector<Par2ByteRange> &damage) {
    std::fstream data(datafile, std::ios::binary | std::ios::in | std::ios::out);
    for (const auto &range : damage) {
      for (u64 offset = range.offset; offset < range.offset + range.length; ++offset) {
        data.seekg(offset);
        const char byte = (char)data.get();
        data.seekp(offset);
        data.put((char)(byte ^ 0xff));
      }
    }
  }

  // Add the index file and the first recovery volumes
  Result Add(Par2Verifier &verifier, u32 volumes) {
    Result result = verifier.AddPar2File(name + ".par2", false);
    for (u32 volume = 0; volume < volumes && result == eSuccess; ++volume)
      result = verifier.AddPar2File(name + ".vol" + std::to_string(volume) + "+1.par2", false);
    return result;
  }

  std::vector<char> Read() const {
    std::ifstream data(datafile, std::ifstream::in | std::ifstream::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(data)), std::istreambuf_iterator<char>());
  }

  std::string name;
  std::string datafile;
  std::vector<char> original;
  std::vector<Par2ByteRange> ranges;
  Result created;
};

// Ranges in two files of 8 blocks, each with two blocks damaged at one offset,
// repaired in place from two recovery blocks. The second file's blocks do not
// start at block 0 of the set, so its ranges are placed by its own first block.
static int RepairRangesInTwoFiles(const std::string &name) {
  const std::vector<std::string> datafiles = {name + ".a", name + ".b"};
  const std::vector<std::string> leftovers = {datafiles[0], datafiles[1], datafiles[0] + ".1", datafiles[1] + ".1",
                                              name + ".par2", name + ".vol0+1.par2", name + ".vol1+1.par2"};
  for (const std::string &leftover : leftovers)
    remove(leftover.c_str());

  std::vector<std::vector<char> > originals(2);
  for (size_t file = 0; file < 2; ++file) {
    for (int i = 0; i < 8 * 4096; ++i)
      originals[file].push_back((char)(i * 31 + i / 256 + i / 4099 + (int)file * 7));
    std::ofstream data(datafiles[file], std::ofstream::out | std::ofstream::binary);
    data.write(originals[file].data(), originals[file].size());
  }

  Result result = eSuccess;
  for (u32 firstblock = 0; firstblock < 2 && result == eSuccess; ++firstblock) {
    Par2Creator creator("");
    creator.SetSourceFiles(datafiles);
    creator.SetBlockSize(4096);
    creator.SetRecoveryBlockCount(1);
    creator.SetFirstRecoveryBlock(firstblock);

    remove((name + ".par2").c_str());
    result = creator.Create(name);
  }

  const std::vector<std::vector<Par2ByteRange> > ranges = {{{1 * 4096 + 100, 100}, {3 * 4096 + 100, 100}},
                                                           {{2 * 4096 + 3000, 100}, {5 * 4096 + 3000, 100}}};
  for (size_t file = 0; file < 2 && result == eSuccess; ++file) {
    std::fstream data(datafiles[file], std::ios::binary | std::ios::in | std::ios::out);
    for (const auto &range : ranges[file]) {
      for (u64 offset = range.offset; offset < range.offset + range.length; ++offset) {
        data.seekp(offset);
        data.put((char)(originals[file][offset] ^ 0xff));
      }
    }
  }

  Par2Verifier verifier("");
  verifier.SetInPlaceRepair(true);
  if (result == eSuccess)
    result = verifier.AddPar2File(name + ".par2", true);
  for (size_t file = 0; file < 2 && result == eSuccess; ++file) {
    if (!verifier.SetDamagedRanges(datafiles[file], ranges[file]))
      result = eLogicError;
  }
  if (result == eSuccess || result == eRepairNotPossible)
    result = verifier.Verify();
  if (result == eSuccess || result == eRepairPossible || result == eRepairNotPossible)
    result = verifier.Repair();

  int failed = 0;
  if (result != eSuccess) {
    std::cerr << "repairing two files with ranges returned " << result << std::endl;
    failed = 1;
  } else {
    for (size_t file = 0; file < 2; ++file) {
      std::ifstream data(datafiles[file], std::ifstream::in | std::ifstream::binary);
      if (std::vector<char>((std::istreambuf_iterator<char>(data)), std::istreambuf_iterator<char>()) != originals[file]) {
        std::cerr << "repairing two files with ranges did not restore " << datafiles[file] << std::endl;
        failed = 1;
      }
    }
  }

  for (const std::string &leftover : leftovers)
    remove(leftover.c_str());

  return failed;
}

// Three blocks each damaged in one short range are repaired in place from two
// recovery blocks, which ordinary repair says are not enough, as are ranges in
// a set of two files
int test23() {
  RangedSet set("libpar2_test23");
  if (set.created != eSuccess) {
    std::cerr << "creating returned " << set.created << std::endl;
    return 1;
  }

  set.Damage(set.ranges);

  int failed = 0;

  {
    Par2Verifier ordinary("");
    ordinary.SetInPlaceRepair(true);
    Result result = set.Add(ordinary, 2);
    if (result == eSuccess)
      result = ordinary.Verify();

    Par2VerifyResult verified;
    if (result != eRepairNotPossible || !ordinary.GetVerifyResult(&verified) || verified.missingblockcount != 3) {
      std::cerr << "verifying without ranges returned " << result << std::endl;
      failed = 1;
    } else if (ordinary.Repair() != eRepairNotPossible) {
      std::cerr << "repairing without ranges did not say it was not possible" << std::endl;
      failed = 1;
    }
  }

  class Written : public Par2Observer
  {
  public:
    void OnFileDone(Phase phase, const Par2FileResult &result) override
    {
      if (phase == phWriting)
        files.push_back(result);
    }
    std::vector<Par2FileResult> files;
  };

  Written written;
  Par2Verifier verifier("");
  verifier.SetInPlaceRepair(true);
  verifier.SetObserver(&written);
  Result result = set.Add(verifier, 2);
  if (result == eSuccess && !verifier.SetDamagedRanges(set.datafile, set.ranges))
    result = eLogicError;
  if (result == eSuccess || result == eRepairNotPossible)
    result = verifier.Verify();
  if (result == eSuccess || result == eRepairPossible || result == eRepairNotPossible)
    result = verifier.Repair();

  if (result != eSuccess) {
    std::cerr << "repairing with ranges returned " << result << std::endl;
    failed = 1;
  } else if (set.Read() != set.original) {
    std::cerr << "the file repaired with ranges does not match the original" << std::endl;
    failed = 1;
  } else if (std::ifstream(set.datafile + ".1").good()) {
    std::cerr << "the file repaired with ranges was not repaired in place" << std::endl;
    failed = 1;
  } else if (written.files.size() != 1 || written.files[0].byteswritten != 300) {
    std::cerr << "the repair with ranges did not report the 300 bytes it wrote" << std::endl;
    failed = 1;
  }

  if (RepairRangesInTwoFiles("libpar2_test23b"))
    failed = 1;

  return failed;
}

// Bytes outside the ranges are not written: damage in a block with ranges
// which no range names, at an offset where nothing is rebuilt, is left as it is
int test24() {
  RangedSet set("libpar2_test24");
  if (set.created != eSuccess) {
    std::cerr << "creating returned " << set.created << std::endl;
    return 1;
  }

  const u64 unreported = 1 * 4096 + 2000;
  set.Damage(set.ranges);
  set.Damage({{unreported, 1}});

  Par2Verifier verifier("");
  verifier.SetInPlaceRepair(true);
  Result result = set.Add(verifier, 2);
  if (result == eSuccess && !verifier.SetDamagedRanges(set.datafile, set.ranges))
    result = eLogicError;
  if (result == eSuccess || result == eRepairNotPossible)
    result = verifier.Verify();
  if (result == eSuccess || result == eRepairPossible || result == eRepairNotPossible)
    result = verifier.Repair(false);

  std::vector<char> expected = set.original;
  expected[unreported] = (char)(expected[unreported] ^ 0xff);

  if (result != eSuccess) {
    std::cerr << "repairing with ranges returned " << result << std::endl;
    return 1;
  }
  if (set.Read() != expected) {
    std::cerr << "repairing with ranges did not write exactly the ranges" << std::endl;
    return 1;
  }

  return 0;
}

// Without in-place repair, or with data skipping on, the blocks the ranges
// touch are rebuilt whole: two recovery blocks are not enough and three are,
// and a repair which falls short leaves the file as it was
int test25() {
  RangedSet set("libpar2_test25");
  if (set.created != eSuccess) {
    std::cerr << "creating returned " << set.created << std::endl;
    return 1;
  }

  set.Damage(set.ranges);
  const std::vector<char> damaged = set.Read();

  struct Case {
    const char *name;
    bool inplace;
    bool skipping;
    u32 volumes;
    Result expected;
  };
  const Case cases[] = {
    {"without in-place repair", false, false, 2, eRepairNotPossible},
    {"with data skipping", true, true, 2, eRepairNotPossible},
    {"without in-place repair and with a third recovery block", false, false, 3, eSuccess},
    {"with data skipping and a third recovery block", true, true, 3, eSuccess},
  };

  for (const Case &test : cases) {
    Par2Verifier verifier("");
    verifier.SetInPlaceRepair(test.inplace);
    verifier.SetDataSkipping(test.skipping);
    Result result = set.Add(verifier, test.volumes);
    if (result == eSuccess && !verifier.SetDamagedRanges(set.datafile, set.ranges))
      result = eLogicError;
    if (result == eSuccess || result == eRepairNotPossible)
      result = verifier.Verify();
    if (result == eSuccess || result == eRepairPossible || result == eRepairNotPossible)
      result = verifier.Repair();

    if (result != test.expected) {
      std::cerr << "repairing " << test.name << " returned " << result << std::endl;
      return 1;
    }

    const bool backup = std::ifstream(set.datafile + ".1").good();
    if (test.expected == eSuccess && (set.Read() != set.original || !backup)) {
      std::cerr << "repairing " << test.name << " did not write a new copy of the original" << std::endl;
      return 1;
    }
    if (test.expected != eSuccess && (set.Read() != damaged || backup)) {
      std::cerr << "repairing " << test.name << " did not leave the file as it was" << std::endl;
      return 1;
    }
    if (test.expected != eSuccess && verifier.GetDamagedRanges().size() != 1) {
      std::cerr << "repairing " << test.name << " forgot the ranges" << std::endl;
      return 1;
    }
  }

  return 0;
}

// Ranges naming a file the set does not describe are refused, and a repair
// forgets the ranges it was given
int test26() {
  RangedSet set("libpar2_test26");
  if (set.created != eSuccess) {
    std::cerr << "creating returned " << set.created << std::endl;
    return 1;
  }

  set.Damage(set.ranges);

  Par2Verifier verifier("");
  verifier.SetInPlaceRepair(true);
  Result result = set.Add(verifier, 2);
  if (result != eSuccess) {
    std::cerr << "adding the set returned " << result << std::endl;
    return 1;
  }

  if (verifier.SetDamagedRanges("libpar2_test26.other", set.ranges) || !verifier.GetDamagedRanges().empty()) {
    std::cerr << "ranges naming a file the set does not describe were taken" << std::endl;
    return 1;
  }

  if (!verifier.SetDamagedRanges(set.datafile, set.ranges) || verifier.GetDamagedRanges().size() != 1) {
    std::cerr << "ranges naming the set's file were not taken" << std::endl;
    return 1;
  }

  result = verifier.Verify();
  if (result == eSuccess || result == eRepairPossible || result == eRepairNotPossible)
    result = verifier.Repair();

  if (result != eSuccess || !verifier.GetDamagedRanges().empty()) {
    std::cerr << "repairing returned " << result << " and kept " << verifier.GetDamagedRanges().size()
              << " files' ranges" << std::endl;
    return 1;
  }

  return 0;
}

// The verify result says how many recovery blocks a repair needs before any are
// held: the most blocks damaged at one offset with ranges, two here, and every
// missing block without them, and holding that many makes the repair possible
int test27() {
  RangedSet set("libpar2_test27");
  if (set.created != eSuccess) {
    std::cerr << "creating returned " << set.created << std::endl;
    return 1;
  }

  set.Damage(set.ranges);

  struct Case {
    const char *name;
    bool inplace;
    bool ranges;
    u32 needed;
  };
  const Case cases[] = {
    {"without ranges", true, false, 3},
    {"without in-place repair", false, true, 3},
    {"with ranges", true, true, 2},
  };

  for (const Case &test : cases) {
    Par2Verifier verifier("");
    verifier.SetInPlaceRepair(test.inplace);
    Result result = set.Add(verifier, 0);
    if (result == eSuccess && test.ranges && !verifier.SetDamagedRanges(set.datafile, set.ranges))
      result = eLogicError;
    if (result == eSuccess)
      result = verifier.Verify();

    Par2VerifyResult verified;
    if (result != eRepairNotPossible || !verifier.GetVerifyResult(&verified)) {
      std::cerr << "verifying " << test.name << " with no recovery blocks returned " << result << std::endl;
      return 1;
    }
    if (verified.missingblockcount != 3 || verified.recoveryblocksneeded != test.needed) {
      std::cerr << "verifying " << test.name << " said " << verified.recoveryblocksneeded
                << " recovery blocks are needed, not " << test.needed << std::endl;
      return 1;
    }

    for (u32 volume = 0; volume < test.needed; ++volume) {
      if (verifier.AddPar2File(set.name + ".vol" + std::to_string(volume) + "+1.par2", false) != eSuccess
          || !verifier.GetVerifyResult(&verified)) {
        std::cerr << "adding volume " << volume << " " << test.name << " failed" << std::endl;
        return 1;
      }
      const bool enough = volume + 1 == test.needed;
      if ((verified.recoveryblockcount >= verified.recoveryblocksneeded) != enough) {
        std::cerr << "with " << volume + 1 << " recovery blocks " << test.name << " the result said "
                  << verified.recoveryblocksneeded << " are needed" << std::endl;
        return 1;
      }
    }

    if (test.ranges && test.inplace && verifier.Verify() != eRepairPossible) {
      std::cerr << "verifying " << test.name << " and enough recovery blocks did not say repair is possible"
                << std::endl;
      return 1;
    }
  }

  // One recovery block short of the figure, the repair writes nothing
  {
    const std::vector<char> damaged = set.Read();
    Par2Verifier verifier("");
    verifier.SetInPlaceRepair(true);
    Result result = set.Add(verifier, 1);
    if (result == eSuccess && !verifier.SetDamagedRanges(set.datafile, set.ranges))
      result = eLogicError;
    if (result == eSuccess)
      result = verifier.Verify();
    if (result == eRepairNotPossible)
      result = verifier.Repair();
    if (result != eRepairNotPossible || set.Read() != damaged) {
      std::cerr << "repairing with ranges and one recovery block returned " << result << std::endl;
      return 1;
    }
  }

  // Holding the figure for ranges, the repair succeeds
  Par2Verifier verifier("");
  verifier.SetInPlaceRepair(true);
  Result result = set.Add(verifier, 2);
  if (result == eSuccess && !verifier.SetDamagedRanges(set.datafile, set.ranges))
    result = eLogicError;
  if (result == eSuccess)
    result = verifier.Verify();
  if (result == eRepairPossible)
    result = verifier.Repair();
  if (result != eSuccess || set.Read() != set.original) {
    std::cerr << "repairing with ranges and two recovery blocks returned " << result << std::endl;
    return 1;
  }

  return 0;
}

// The MD5 of a block of data, a short block padded out with zeros
static std::array<u8, 16> BlockMD5(const std::vector<char> &data, u64 offset, u64 blocksize) {
  const u64 length = std::min<u64>(blocksize, data.size() - offset);

  MD5Context context;
  context.Update(data.data() + offset, length);
  context.Update(blocksize - length);
  MD5Hash hash;
  context.Final(hash);

  std::array<u8, 16> md5;
  memcpy(md5.data(), hash.hash, md5.size());
  return md5;
}

// GetBlockChecksums gives the MD5 the set records for each block alongside its
// CRC32, the short last block hashed with the zero padding that fills it out
int test28() {
  const std::string name = "libpar2_test28";
  const std::string datafile = name + ".data";
  const u64 blocksize = 4096;
  const u64 filesize = 3 * blocksize + 1000;

  std::vector<char> data;
  for (u64 i = 0; i < filesize; ++i)
    data.push_back((char)(i * 17 + i / 251));
  {
    std::ofstream out(datafile, std::ofstream::out | std::ofstream::binary);
    out.write(data.data(), data.size());
  }

  int failed = 0;
  {
    Par2Creator creator("");
    creator.SetSourceFiles(std::vector<std::string>(1, datafile));
    creator.SetBlockSize(blocksize);
    creator.SetRecoveryBlockCount(1);
    Result result = creator.Create(name);

    Par2Verifier verifier("");
    if (result == eSuccess)
      result = verifier.AddPar2File(name + ".par2", false);

    std::vector<u32> crcs;
    std::vector<std::array<u8, 16> > md5s;
    if (result != eSuccess) {
      std::cerr << "creating and adding returned " << result << std::endl;
      failed = 1;
    } else if (!verifier.GetBlockChecksums(datafile, &crcs, &md5s) || crcs.size() != 4 || md5s.size() != 4) {
      std::cerr << "GetBlockChecksums did not give a CRC32 and an MD5 for each of the 4 blocks" << std::endl;
      failed = 1;
    } else {
      for (u64 block = 0; block < 4; ++block) {
        if (md5s[block] != BlockMD5(data, block * blocksize, blocksize)) {
          std::cerr << "the MD5 of block " << block << " is not that of its padded bytes" << std::endl;
          failed = 1;
        }
      }
    }

    std::vector<u32> crcsonly;
    if (!verifier.GetBlockChecksums(datafile, &crcsonly) || crcsonly != crcs) {
      std::cerr << "GetBlockChecksums without MD5s did not give the same CRC32s" << std::endl;
      failed = 1;
    }

    md5s.assign(2, std::array<u8, 16>());
    if (verifier.GetBlockChecksums(name + ".other", &crcs, &md5s) || !md5s.empty()) {
      std::cerr << "GetBlockChecksums of a file not in the set did not clear the MD5s" << std::endl;
      failed = 1;
    }
  }

  for (const std::string &leftover : {datafile, name + ".par2", name + ".vol0+1.par2"})
    remove(leftover.c_str());

  return failed;
}

// Damage under-reported in a block with ranges is read as intact, so the block
// rebuilt at the same offset comes out wrong too: the read-back reports the
// repair as failed, the MD5s find the two wrong blocks, and a second repair
// which vouches only for the rest and leaves those two kbUnknown restores the
// file from the same two recovery blocks
int test29() {
  RangedSet set("libpar2_test29");
  if (set.created != eSuccess) {
    std::cerr << "creating returned " << set.created << std::endl;
    return 1;
  }

  set.Damage(set.ranges);
  set.Damage({{1 * 4096 + 3050, 1}});

  std::vector<KnownBlock> known;
  {
    Par2Verifier verifier("");
    verifier.SetInPlaceRepair(true);
    Result result = set.Add(verifier, 2);
    if (result == eSuccess && !verifier.SetDamagedRanges(set.datafile, set.ranges))
      result = eLogicError;
    if (result == eSuccess || result == eRepairNotPossible)
      result = verifier.Verify();
    if (result == eSuccess || result == eRepairPossible || result == eRepairNotPossible)
      result = verifier.Repair();

    if (result != eRepairFailed) {
      std::cerr << "repairing with under-reported ranges returned " << result << std::endl;
      return 1;
    }

    std::vector<u32> crcs;
    std::vector<std::array<u8, 16> > md5s;
    if (!verifier.GetBlockChecksums(set.datafile, &crcs, &md5s) || md5s.size() != 8) {
      std::cerr << "GetBlockChecksums did not give the 8 MD5s" << std::endl;
      return 1;
    }

    const std::vector<char> written = set.Read();
    for (size_t block = 0; block < md5s.size(); ++block)
      known.push_back(md5s[block] == BlockMD5(written, block * 4096, 4096) ? kbPresent : kbUnknown);
  }

  const std::vector<KnownBlock> expected = {kbPresent, kbUnknown, kbPresent, kbPresent,
                                            kbPresent, kbUnknown, kbPresent, kbPresent};
  if (known != expected) {
    std::cerr << "the MD5s did not find blocks 1 and 5 wrong after the failed repair" << std::endl;
    return 1;
  }

  Par2Verifier verifier("");
  verifier.SetInPlaceRepair(true);
  Result result = set.Add(verifier, 2);
  if (result == eSuccess && !verifier.SetKnownBlocks(set.datafile, known))
    result = eLogicError;
  if (result == eSuccess || result == eRepairNotPossible)
    result = verifier.Verify();
  if (result == eSuccess || result == eRepairPossible)
    result = verifier.Repair();

  if (result != eSuccess) {
    std::cerr << "repairing again with blocks 1 and 5 kbUnknown returned " << result << std::endl;
    return 1;
  }
  if (set.Read() != set.original) {
    std::cerr << "repairing again did not restore the original" << std::endl;
    return 1;
  }

  return 0;
}

// A reference processor which counts how often it is built
class CountingProcessor : public Processor
{
public:
  CountingProcessor(u32 threads, u32 *built) : rs(), inner(rs, threads) {++*built;}

  bool Init(size_t maxlength, u32 outputcount) override {return inner.Init(maxlength, outputcount);}
  void SetChunkLength(size_t length) override {inner.SetChunkLength(length);}
  void ResetOutput(void) override {inner.ResetOutput();}
  void WaitForAdd(void) override {inner.WaitForAdd();}
  std::future<void> AddInput(const void *data, size_t length, u32 inputindex, const u16 *factors) override
  {
    return inner.AddInput(data, length, inputindex, factors);
  }
  void EndInput(void) override {inner.EndInput();}
  bool GetOutput(u32 index, void *out) override {return inner.GetOutput(index, out);}

protected:
  ReedSolomon<Galois16> rs;
  ReferenceProcessor inner;
};

// A counting processor which solves the erasures it is offered itself, once
// for each erased set, and counts the offers and the sets it solved
class SolvingProcessor : public CountingProcessor
{
public:
  SolvingProcessor(u32 threads, u32 *built, u32 *offered, u32 *solved)
    : CountingProcessor(threads, built), offered(offered), solved(solved) {}

  bool Init(size_t maxlength, u32 _outputcount) override
  {
    outputcount = _outputcount;
    columns.clear();
    return CountingProcessor::Init(maxlength, _outputcount);
  }

  bool OfferErasures(const std::vector<bool> &present, std::vector<u16> &exponents) override
  {
    ++*offered;
    std::unique_ptr<ReedSolomon<Galois16> > &solver = solvers[present];
    if (!solver) {
      solver.reset(new ReedSolomon<Galois16>());
      if (!solver->SetInput(present))
        return false;
      for (u16 exponent : exponents)
        solver->SetOutput(true, exponent);
      if (!solver->Compute(0))
        return false;
      ++*solved;
    }
    exponents = solver->UsedExponents();
    current = solver.get();
    columns.clear();
    return true;
  }

  std::future<void> AddInput(const void *data, size_t length, u32 inputindex, const u16 *factors) override
  {
    if (!factors) {
      std::vector<u16> &column = columns[inputindex];
      if (column.empty()) {
        for (u32 output = 0; output < outputcount; output++)
          column.push_back(current->GetFactor(inputindex, output));
      }
      factors = column.data();
    }
    return CountingProcessor::AddInput(data, length, inputindex, factors);
  }

private:
  u32 *offered;
  u32 *solved;
  u32 outputcount = 0;
  std::map<std::vector<bool>, std::unique_ptr<ReedSolomon<Galois16> > > solvers;
  const ReedSolomon<Galois16> *current = 0;
  std::map<u32, std::vector<u16> > columns;
};

// A repair of four damaged regions builds a processor for each of them, and
// an ordinary repair builds one, and both repair the file. With a processor
// which solves its own erasures par2 solves none of them, and each of the four
// processors is offered its region's erased set once and solves it.
int test30() {
  RangedSet set("libpar2_test30");
  if (set.created != eSuccess) {
    std::cerr << "creating returned " << set.created << std::endl;
    return 1;
  }

  const std::vector<Par2ByteRange> wholeblock = {{2 * 4096, 4096}};

  struct Case {
    const char *name;
    bool ranges;
    u32 built;
  };
  const Case cases[] = {
    {"ranges", true, 4},
    {"no ranges", false, 1},
  };

  for (const Case &test : cases) {
    const std::vector<Par2ByteRange> &damage = test.ranges ? set.ranges : wholeblock;
    set.Damage(damage);

    u32 built = 0;

    Backends backends;
    backends.processor = [&built](const ProcessorConfig &config) {
      return std::unique_ptr<Processor>(new CountingProcessor(config.numthreads, &built));
    };

    Par2Verifier verifier("", backends);
    verifier.SetInPlaceRepair(true);
    Result result = set.Add(verifier, test.ranges ? 2 : 1);
    if (result == eSuccess && test.ranges && !verifier.SetDamagedRanges(set.datafile, damage))
      result = eLogicError;
    if (result == eSuccess || result == eRepairNotPossible)
      result = verifier.Verify();
    if (result == eSuccess || result == eRepairPossible || result == eRepairNotPossible)
      result = verifier.Repair();

    if (result != eSuccess) {
      std::cerr << "repairing with " << test.name << " returned " << result << std::endl;
      return 1;
    }
    if (set.Read() != set.original) {
      std::cerr << "repairing with " << test.name << " did not restore the original" << std::endl;
      return 1;
    }
    if (built != test.built) {
      std::cerr << "repairing with " << test.name << " built " << built << " processors, not " << test.built
                << std::endl;
      return 1;
    }
  }

  class Solving : public Par2Observer
  {
  public:
    void OnProgress(Phase phase, u32) override
    {
      if (phase == phConstructing || phase == phSolving)
        reports++;
    }
    u32 reports = 0;
  };

  set.Damage(set.ranges);

  u32 built = 0, offered = 0, solved = 0;
  Backends backends;
  backends.processor = [&](const ProcessorConfig &config) {
    return std::unique_ptr<Processor>(new SolvingProcessor(config.numthreads, &built, &offered, &solved));
  };

  Solving solving;
  Par2Verifier verifier("", backends);
  verifier.SetInPlaceRepair(true);
  verifier.SetObserver(&solving);
  Result result = set.Add(verifier, 2);
  if (result == eSuccess && !verifier.SetDamagedRanges(set.datafile, set.ranges))
    result = eLogicError;
  if (result == eSuccess || result == eRepairNotPossible)
    result = verifier.Verify();
  if (result == eSuccess || result == eRepairPossible || result == eRepairNotPossible)
    result = verifier.Repair();

  if (result != eSuccess || set.Read() != set.original) {
    std::cerr << "repairing with a processor solving its own erasures returned " << result << std::endl;
    return 1;
  }
  if (solving.reports != 0) {
    std::cerr << "par2 solved erasures the processor had solved" << std::endl;
    return 1;
  }
  if (built != 4 || offered != 4 || solved != 4) {
    std::cerr << "the processor was built " << built << " times, offered " << offered << " erasures and solved "
              << solved << ", not 4, 4 and 4" << std::endl;
    return 1;
  }

  return 0;
}

// A file whose every block is damaged in one short range at an offset of its
// own is cut into more regions than a repair works through, so the regions are
// joined while two recovery blocks cover them: the file is restored, and bytes
// beyond the ranges are rebuilt and written as they were
int test31() {
  const std::string name = "libpar2_test31";
  const std::string datafile = name + ".data";
  const std::vector<std::string> leftovers = {datafile, datafile + ".1", name + ".par2",
                                              name + ".vol0+1.par2", name + ".vol1+1.par2"};
  for (const std::string &leftover : leftovers)
    remove(leftover.c_str());

  const u32 blockcount = 2 * MAX_REPAIR_REGIONS + 2;
  std::vector<char> original;
  for (u32 i = 0; i < blockcount * 4096; ++i)
    original.push_back((char)(i * 31 + i / 256 + i / 4099));
  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    data.write(original.data(), original.size());
  }

  Result result = eSuccess;
  for (u32 firstblock = 0; firstblock < 2 && result == eSuccess; ++firstblock) {
    Par2Creator creator("");
    creator.SetSourceFiles(std::vector<std::string>(1, datafile));
    creator.SetBlockSize(4096);
    creator.SetRecoveryBlockCount(1);
    creator.SetFirstRecoveryBlock(firstblock);

    remove((name + ".par2").c_str());
    result = creator.Create(name);
  }

  std::vector<Par2ByteRange> ranges;
  for (u32 block = 0; block < blockcount; ++block)
    ranges.push_back({block * 4096 + 100 + block * 2 * (3800 / (2 * blockcount)), 20});

  {
    std::fstream data(datafile, std::ios::binary | std::ios::in | std::ios::out);
    for (const auto &range : ranges) {
      for (u64 offset = range.offset; offset < range.offset + range.length; ++offset) {
        data.seekp(offset);
        data.put((char)(original[offset] ^ 0xff));
      }
    }
  }

  class Written : public Par2Observer
  {
  public:
    void OnFileDone(Phase phase, const Par2FileResult &result) override
    {
      if (phase == phWriting)
        byteswritten += result.byteswritten;
    }
    u64 byteswritten = 0;
  };

  Written written;
  Par2Verifier verifier("");
  verifier.SetInPlaceRepair(true);
  verifier.SetObserver(&written);
  if (result == eSuccess)
    result = verifier.AddPar2File(name + ".par2", true);
  if (result == eSuccess && !verifier.SetDamagedRanges(datafile, ranges))
    result = eLogicError;
  if (result == eSuccess || result == eRepairNotPossible)
    result = verifier.Verify();
  if (result == eSuccess || result == eRepairPossible || result == eRepairNotPossible)
    result = verifier.Repair();

  int failed = 0;
  std::ifstream data(datafile, std::ifstream::in | std::ifstream::binary);
  if (result != eSuccess) {
    std::cerr << "repairing many regions returned " << result << std::endl;
    failed = 1;
  } else if (std::vector<char>((std::istreambuf_iterator<char>(data)), std::istreambuf_iterator<char>()) != original) {
    std::cerr << "repairing many regions did not restore the file" << std::endl;
    failed = 1;
  } else if (written.byteswritten <= 20 * (u64)blockcount) {
    std::cerr << "repairing many regions wrote " << written.byteswritten << " bytes, no more than the ranges" << std::endl;
    failed = 1;
  }
  data.close();

  for (const std::string &leftover : leftovers)
    remove(leftover.c_str());

  return failed;
}

// A processor which multiplies each submission on a thread of its own, one at
// a time, and counts the submissions being multiplied across every processor
class OverlappingProcessor : public Processor
{
public:
  OverlappingProcessor(const ProcessorConfig &config, std::vector<u32> *threads, std::atomic<u32> *active,
                       std::atomic<u32> *most)
    : active(active), most(most) {threads->push_back(config.numthreads);}

  bool Init(size_t _maxlength, u32 outputcount) override
  {
    maxlength = _maxlength;
    outputs.assign(outputcount, std::vector<u8>((maxlength + 3) & ~(size_t)3));
    return true;
  }
  void SetChunkLength(size_t length) override {chunklength = length;}
  void ResetOutput(void) override {for (auto &output : outputs) std::fill(output.begin(), output.end(), 0);}
  void WaitForAdd(void) override {}
  std::future<void> AddInput(const void *data, size_t length, u32, const u16 *factors) override
  {
    std::shared_future<void> done = std::async(std::launch::async, [this, data, length, factors] {
      std::lock_guard<std::mutex> lock(mutex);
      const u32 now = ++*active;
      for (u32 seen = *most; now > seen && !most->compare_exchange_weak(seen, now);) {}
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      for (size_t output = 0; output < outputs.size(); output++)
        rs.MultiplyAdd(factors[output], length, data, outputs[output].data());
      --*active;
    }).share();
    pending.push_back(done);
    return std::async(std::launch::deferred, [done] {done.get();});
  }
  void EndInput(void) override
  {
    for (std::shared_future<void> &done : pending)
      done.get();
    pending.clear();
  }
  bool GetOutput(u32 index, void *out) override
  {
    memcpy(out, outputs[index].data(), chunklength);
    return true;
  }

private:
  ReedSolomon<Galois16> rs;
  std::mutex mutex;
  std::atomic<u32> *active;
  std::atomic<u32> *most;
  size_t maxlength = 0;
  size_t chunklength = 0;
  std::vector<std::vector<u8> > outputs;
  std::vector<std::shared_future<void> > pending;
};

// A repair of four damaged regions shares the threads it is given among the
// processors it builds, one each when there are no more threads than regions
// and those left over by the bytes each rebuilds otherwise, and has no more
// submissions multiplied at once than it has threads
int test32() {
  RangedSet set("libpar2_test32");
  if (set.created != eSuccess) {
    std::cerr << "creating returned " << set.created << std::endl;
    return 1;
  }

  struct Case {
    u32 threads;
    std::vector<u32> shares;
  };
  const Case cases[] = {
    {2, {1, 1, 1, 1}},
    {6, {1, 2, 1, 2}},
  };

  for (const Case &test : cases) {
    set.Damage(set.ranges);

    std::vector<u32> shares;
    std::atomic<u32> active(0), most(0);
    Backends backends;
    backends.processor = [&](const ProcessorConfig &config) {
      return std::unique_ptr<Processor>(new OverlappingProcessor(config, &shares, &active, &most));
    };

    Par2Verifier verifier("", backends);
    verifier.SetInPlaceRepair(true);
    verifier.SetThreadCounts(test.threads, 0);
    Result result = set.Add(verifier, 2);
    if (result == eSuccess && !verifier.SetDamagedRanges(set.datafile, set.ranges))
      result = eLogicError;
    if (result == eSuccess || result == eRepairNotPossible)
      result = verifier.Verify();
    if (result == eSuccess || result == eRepairPossible || result == eRepairNotPossible)
      result = verifier.Repair();

    if (result != eSuccess || set.Read() != set.original) {
      std::cerr << "repairing with " << test.threads << " threads returned " << result << std::endl;
      return 1;
    }
    if (shares != test.shares) {
      std::cerr << "repairing with " << test.threads << " threads did not share them among the processors" << std::endl;
      return 1;
    }
    if (most > test.threads) {
      std::cerr << "repairing with " << test.threads << " threads multiplied " << most << " submissions at once"
                << std::endl;
      return 1;
    }
  }

  return 0;
}

// A counting processor which adds up the output buffers it is built with
class SizedProcessor : public CountingProcessor
{
public:
  SizedProcessor(u32 threads, u32 *built, size_t *buffered)
    : CountingProcessor(threads, built), buffered(buffered) {}

  bool Init(size_t maxlength, u32 outputcount) override
  {
    *buffered += maxlength * outputcount;
    return CountingProcessor::Init(maxlength, outputcount);
  }

private:
  size_t *buffered;
};

// The processors of a repair of damaged ranges together hold no more output
// than the memory limit allows, and repair the file.
int test33() {
  const std::string name = "libpar2_test33";
  const std::string datafile = name + ".data";
  const std::vector<std::string> leftovers = {datafile, datafile + ".1", name + ".par2", name + ".vol0+1.par2"};
  for (const std::string &leftover : leftovers)
    remove(leftover.c_str());

  const u64 blocksize = 2 * 1048576;
  std::vector<char> original;
  for (u64 i = 0; i < 4 * blocksize; ++i)
    original.push_back((char)(i * 31 + i / 256 + i / 4099));
  {
    std::ofstream data(datafile, std::ofstream::out | std::ofstream::binary);
    data.write(original.data(), original.size());
  }

  Par2Creator creator("");
  creator.SetSourceFiles(std::vector<std::string>(1, datafile));
  creator.SetBlockSize(blocksize);
  creator.SetRecoveryBlockCount(1);
  Result result = creator.Create(name);

  const std::vector<Par2ByteRange> damage = {{1 * blocksize, blocksize / 2}, {3 * blocksize + blocksize / 2, blocksize / 2}};
  {
    std::fstream data(datafile, std::ios::binary | std::ios::in | std::ios::out);
    for (const auto &range : damage) {
      data.seekp(range.offset);
      data.write(std::string(range.length, '\0').data(), range.length);
    }
  }

  const size_t memorylimit = 1048576;
  u32 built = 0;
  size_t buffered = 0;
  Backends backends;
  backends.processor = [&built, &buffered](const ProcessorConfig &config) {
    return std::unique_ptr<Processor>(new SizedProcessor(config.numthreads, &built, &buffered));
  };

  Par2Verifier verifier("", backends);
  verifier.SetInPlaceRepair(true);
  verifier.SetMemoryLimit(memorylimit);
  if (result == eSuccess)
    result = verifier.AddPar2File(name + ".par2", true);
  if (result == eSuccess && !verifier.SetDamagedRanges(datafile, damage))
    result = eLogicError;
  if (result == eSuccess || result == eRepairNotPossible)
    result = verifier.Verify();
  if (result == eSuccess || result == eRepairPossible || result == eRepairNotPossible)
    result = verifier.Repair();

  std::ifstream data(datafile, std::ifstream::in | std::ifstream::binary);
  const std::vector<char> repaired((std::istreambuf_iterator<char>(data)), std::istreambuf_iterator<char>());
  data.close();

  int failed = 0;
  if (result != eSuccess || repaired != original) {
    std::cerr << "repairing under a memory limit returned " << result << std::endl;
    failed = 1;
  }
  else if (built != 2 || buffered > memorylimit) {
    std::cerr << "the repair built " << built << " processors holding " << buffered
              << " bytes of output, not 2 within " << memorylimit << std::endl;
    failed = 1;
  }

  for (const std::string &leftover : leftovers)
    remove(leftover.c_str());

  return failed;
}

// While one transfer buffer is being hashed, the creator can read the next.
// Give the blocks different contents so that reordering or reusing a buffer
// too soon changes the hashes checked by the verifier.
int test34() {
  const std::string name = "libpar2_test34";
  const std::string first = name + "_a.data";
  const std::string second = name + "_b.data";
  const std::string index = name + ".par2";
  const std::string volume = name + ".vol0+2.par2";
  const size_t blocksize = 4096;

  auto cleanup = [&]() {
    for (const auto &file : {first, second, index, volume})
      remove(file.c_str());
  };
  cleanup();
  auto write = [](const std::string &file, size_t size) {
    std::ofstream out(file, std::ios::binary);
    for (size_t i = 0; i < size; ++i)
      out.put((char)(i / 251 + i));
  };
  write(first, 8 * blocksize - 123);
  write(second, 3 * blocksize + 77);

  enum Action { Normal, Cancel, Fail, OutOfMemory };
  struct TestHasher : ReferenceHasher {
    TestHasher(Action action, Par2Creator *creator) : action(action), creator(creator) {}

    void SubmitBlocks(const void *data, u32 count, size_t length) override {
      if (++calls == 2) {
        if (action == Cancel)
          creator->Cancel();
        if (action == Fail)
          throw std::runtime_error("hash failed");
      }
      ReferenceHasher::SubmitBlocks(data, count, length);
    }

    void CollectBlocks(void *out, u32 count) override {
      if (action == OutOfMemory && calls == 8)
        throw std::bad_alloc();
      ReferenceHasher::CollectBlocks(out, count);
    }

    Action action;
    Par2Creator *creator;
    u32 calls = 0;
  };

  int failed = 0;
  for (Action action : {Normal, Cancel, Fail, OutOfMemory}) {
    Par2Creator *handle = nullptr;
    Backends backends;
    backends.hasher = [&](const HasherConfig &) {
      return std::make_unique<TestHasher>(action, handle);
    };
    Par2Creator creator("", backends);
    handle = &creator;
    creator.SetThreadCounts(2, 1);
    // Fail on the final block, where only the last Wait can see the error.
    if (action == OutOfMemory)
      creator.SetSourceFiles({first});
    else
      creator.SetSourceFiles({first, second});
    creator.SetBlockSize(blocksize);
    creator.SetRecoveryBlockCount(2);
    creator.SetRecoveryFileScheme(scUniform, 1);

    const Result result = creator.Create(name);
    if (action == Normal) {
      Par2Verifier verifier("");
      if (result != eSuccess || !DiskFile::FileExists(volume) ||
          verifier.AddPar2File(index, true) != eSuccess || verifier.Verify() != eSuccess) {
        std::cerr << "Could not verify the set created with deferred hashing" << std::endl;
        failed = 1;
      }
      remove(index.c_str());
      remove(volume.c_str());
    } else {
      const Result expected = action == Cancel ? eCancelled : action == Fail ? eLogicError : eMemoryError;
      Par2Error error;
      if (result != expected || DiskFile::FileExists(index) || DiskFile::FileExists(volume) ||
          (action != Cancel && (!creator.GetLastError(&error) ||
           error.code != (action == Fail ? ecInternalError : ecOutOfMemory)))) {
        std::cerr << "Unexpected result or incomplete files after hash failure " << action << std::endl;
        failed = 1;
      }
    }
    if (failed)
      break;
  }
  cleanup();
  return failed;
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
  if (test19()) {
    std::cerr << "FAILED: test19" << std::endl;
    return 1;
  }
  if (test20()) {
    std::cerr << "FAILED: test20" << std::endl;
    return 1;
  }
  if (test21()) {
    std::cerr << "FAILED: test21" << std::endl;
    return 1;
  }

  if (test22()) {
    std::cerr << "FAILED: test22" << std::endl;
    return 1;
  }

  if (test23()) {
    std::cerr << "FAILED: test23" << std::endl;
    return 1;
  }

  if (test24()) {
    std::cerr << "FAILED: test24" << std::endl;
    return 1;
  }

  if (test25()) {
    std::cerr << "FAILED: test25" << std::endl;
    return 1;
  }

  if (test26()) {
    std::cerr << "FAILED: test26" << std::endl;
    return 1;
  }

  if (test27()) {
    std::cerr << "FAILED: test27" << std::endl;
    return 1;
  }

  if (test28()) {
    std::cerr << "FAILED: test28" << std::endl;
    return 1;
  }

  if (test29()) {
    std::cerr << "FAILED: test29" << std::endl;
    return 1;
  }

  if (test30()) {
    std::cerr << "FAILED: test30" << std::endl;
    return 1;
  }

  if (test31()) {
    std::cerr << "FAILED: test31" << std::endl;
    return 1;
  }

  if (test32()) {
    std::cerr << "FAILED: test32" << std::endl;
    return 1;
  }

  if (test33()) {
    std::cerr << "FAILED: test33" << std::endl;
    return 1;
  }

  if (test34()) {
    std::cerr << "FAILED: test34" << std::endl;
    return 1;
  }

  std::cout << "SUCCESS: libpar2_test complete." << std::endl;

  return 0;
}
