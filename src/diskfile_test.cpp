//  This file is part of par2cmdline (a PAR 2.0 compatible file verification and
//  repair tool). See http://parchive.sourceforge.net for details of PAR 2.0.
//
//  Copyright (c) 2003 Peter Brian Clements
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
#include <iterator>
#include <memory>
#ifndef _WIN32
#include <unistd.h>
#include <utime.h>
#endif

#include "libpar2internal.h"

using namespace par2;

#if defined(_WIN32) && !defined(SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE)
#define SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE 0x2
#endif


// The file separator
std::string fs(PATHSEP);


// test static functions
int test1() {
  // create test file using C++ functions
  std::ofstream input1;
  input1.open("input1.txt", std::ofstream::out | std::ofstream::binary);
  const char *input1_contents = "diskfile_test test1 input1.txt";
  input1 << input1_contents;
  input1.close();

  std::ofstream input2;
  input2.open("input2.txt", std::ofstream::out | std::ofstream::binary);
  const char *input2_contents = "diskfile_test test1 input2.txt";
  input2 << input2_contents;
  input2.close();

  if (DiskFile::FileExists("definitely_not_here")) {
    std::cout << "said file exists when it doesn't" << std::endl;
    return 1;
  }
  if (!DiskFile::FileExists("input1.txt")) {
    std::cout << "said file doesn't exists when it does" << std::endl;
    return 1;
  }

  if (DiskFile::GetFileSize("input1.txt") != strlen(input1_contents)) {
    std::cout << "GetFileSize returned wrong value" << std::endl;
    return 1;
  }

  std::unique_ptr< std::list<std::string> > files = DiskFile::FindFiles(".", "input1.txt", false);
  if (files->size() != 1 || *(files->begin()) != "." + fs + "input1.txt") {
    std::cout << "FindFiles failed on exact name" << std::endl;
    std::cout << "   size=" << files->size() << std::endl;
    for (std::list<std::string>::iterator fn = files->begin();
	 fn != files->end();
	 fn++) {
      std::cout << "   " << *fn << std::endl;
    }

    return 1;
  }
  files = DiskFile::FindFiles(".", "input?.txt", false);
  if (files->size() != 2
      || find(files->begin(), files->end(), std::string("." + fs + "input1.txt")) == files->end()
      || find(files->begin(), files->end(), std::string("." + fs + "input2.txt")) == files->end()) {
    std::cout << "FindFiles failed on ?" << std::endl;
    return 1;
  }
  files = DiskFile::FindFiles(".", "input1?.txt", false);
#ifdef _WIN32
  // Under Wine ? matches exactly one character
  if (GetProcAddress(GetModuleHandleA("ntdll.dll"), "wine_get_version") == nullptr
      && (files->size() != 1 || *(files->begin()) != "." + fs + "input1.txt")) {
    std::cout << "FindFiles failed on empty ?" << std::endl;
    return 1;
  }
#else
  if (!files->empty()) {
    std::cout << "FindFiles failed on empty ?" << std::endl;
    return 1;
  }
#endif
  files = DiskFile::FindFiles(".", "input*.txt", false);
  if (files->size() != 2
      || find(files->begin(), files->end(), std::string("." + fs + "input1.txt")) == files->end()
      || find(files->begin(), files->end(), std::string("." + fs + "input2.txt")) == files->end()) {
    std::cout << "FindFiles failed on *" << std::endl;
    return 1;
  }
  files = DiskFile::FindFiles(".", "input1*.txt", false);
  if (files->size() != 1 || *(files->begin()) != "." + fs + "input1.txt") {
    std::cout << "FindFiles failed on empty *" << std::endl;
    return 1;
  }
  files = DiskFile::FindFiles(".", "i*p*t*.txt", false);
  if (files->size() != 2
      || find(files->begin(), files->end(), std::string("." + fs + "input1.txt")) == files->end()
      || find(files->begin(), files->end(), std::string("." + fs + "input2.txt")) == files->end()) {
    std::cout << "FindFiles failed on multiple *" << std::endl;
    return 1;
  }


  { // scope to hide variable names
    std::string path, name;
    DiskFile::SplitFilename("input1.txt", path, name);
    if (path != "." + fs
	|| name != "input1.txt") {
      std::cout << "CanonicalPathname + SplitFilename failed on input1.txt" << std::endl;
      return 1;
    }
    // NB: Keeping value of path, name to see if overwritten
    DiskFile::SplitFilename("." + fs + "input1.txt", path, name);
    if (path != "." + fs
	|| name != "input1.txt") {
      std::cout << "CanonicalPathname + SplitFilename failed on input1.txt" << std::endl;
      return 1;
    }
    DiskFile::SplitFilename("dir" + fs + "input1.txt", path, name);
    if (path != "dir" + fs
	|| name != "input1.txt") {
      std::cout << "CanonicalPathname + SplitFilename failed on input1.txt" << std::endl;
      return 1;
    }
    DiskFile::SplitFilename("multiple" + fs + "dirs" + fs + "input1.txt", path, name);
    if (path != "multiple" + fs + "dirs" + fs
	|| name != "input1.txt") {
      std::cout << "CanonicalPathname + SplitFilename failed on input1.txt" << std::endl;
      return 1;
    }
    DiskFile::SplitFilename(fs + "root_dir" + fs + "input1.txt", path, name);
    if (path != fs + "root_dir" + fs
	|| name != "input1.txt") {
      std::cout << "CanonicalPathname + SplitFilename failed on input1.txt" << std::endl;
      return 1;
    }
  }


  {
    std::string name;
    DiskFile::SplitRelativeFilename("root" + fs + "dir" + fs + "input1.txt",
			    "root" + fs + "dir" + fs,
			    name);
    if (name != "input1.txt") {
      std::cout << "SplitRelativeFilename failed for full path" << std::endl;
      return 1;
    }
    // intentionally reusing name to see if it is overwritten
    DiskFile::SplitRelativeFilename("root" + fs + "dir" + fs + "input1.txt",
			    "root" + fs,
			    name);
    if (name != "dir" + fs + "input1.txt") {
      std::cout << "SplitRelativeFilename failed for partial path" << std::endl;
      return 1;
    }
  }


  { // scope to hide variable names
    std::string path_and_name1 = DiskFile::GetCanonicalPathname("input1.txt");
    std::string path1, name1;
    DiskFile::SplitFilename(path_and_name1, path1, name1);
    if (path_and_name1 != path1 + name1
#ifdef _WIN32
	|| path1.at(1) != ':' || path1.at(2) != fs.at(0)
#else
	|| path1.at(0) != fs.at(0)
#endif
	|| name1 != "input1.txt") {
      std::cout << "CanonicalPathname + SplitFilename failed on input1.txt" << std::endl;
      return 1;
    }
    std::string path_and_name2 = DiskFile::GetCanonicalPathname("input2.txt");
    std::string path2, name2;
    DiskFile::SplitFilename(path_and_name2, path2, name2);
    if (path_and_name2 != path2 + name2
	|| path2 != path1
	|| name2 != "input2.txt") {
      std::cout << "CanonicalPathname + SplitFilename failed on input2.txt" << std::endl;
      return 1;
    }

    // check that ././input1.txt is the same as input1.txt
    std::string path_and_name3 = DiskFile::GetCanonicalPathname("." + fs + "." + fs + "input1.txt");
    if (path_and_name3 != path_and_name1) {
      std::cout << "CanonicalPathname + SplitFilename failed on ././input.txt" << std::endl;
      return 1;
    }
  }


  // delete test files using C++ function
  remove("input1.txt");
  remove("input2.txt");

  return 0;
}


// test non-static functions
int test2() {
  // create test file using C++ functions
  std::ofstream input1;
  input1.open("input1.txt", std::ofstream::out | std::ofstream::binary);
  const char *input1_contents = "diskfile_test test1 input1.txt";
  input1 << input1_contents;
  input1.close();

  // read input1.txt
  {
    DiskFile diskfile(0);
    if (diskfile.IsOpen()) {
      std::cout << "IsOpen failed 1" << std::endl;
      return 1;
    }
    if (diskfile.Exists()) {
      std::cout << "Exists failed 1" << std::endl;
      return 1;
    }
    if (!diskfile.Open("input1.txt")) {
      std::cout << "Open failed" << std::endl;
      return 1;
    }
    if (!diskfile.IsOpen()) {
      std::cout << "IsOpen failed 2" << std::endl;
      return 1;
    }
    if (!diskfile.Exists()) {
      std::cout << "Exists failed 2" << std::endl;
      return 1;
    }
    if (diskfile.FileName() != "input1.txt") {
      std::cout << "FileName failed" << std::endl;
      return 1;
    }
    if (diskfile.FileSize() != strlen(input1_contents)) {
      std::cout << "FileSize failed" << std::endl;
      return 1;
    }
    const size_t buffer_len = strlen(input1_contents)+1;  // for end-of-string
    u8 *buffer = new u8[buffer_len];
    // put end-of-string in buffer.
    buffer[buffer_len-1] = '\0';

    if (!diskfile.Read(0, buffer, buffer_len - 1)) {
      std::cout << "Read whole file returned false" << std::endl;
      return 1;
    }
    if (std::string(input1_contents) != (char *) buffer) {
      std::cout << "Read did not read contents correctly" << std::endl;
      std::cout << "read     \"" << buffer << "\"" << std::endl;
      std::cout << "expected \"" << input1_contents << "\"" << std::endl;
      return 1;
    }

    // random reads
    srand(345087209);
    for (int i = 0; i < 100; i++) {
      // length is always at least 1.
      const u64 offset = rand() % (buffer_len-1-1);
      const size_t length = 1+(rand() % (buffer_len - 1 - offset-1));
      if (!diskfile.Read(offset, buffer + offset, length)) {
	std::cout << "Read partial file returned false" << std::endl;
	std::cout << "   offset=" << offset << std::endl;
	std::cout << "   length=" << length << std::endl;
	std::cout << "   strlen=" << strlen(input1_contents) << std::endl;
	return 1;
      }
      if (std::string(input1_contents) != (char *) buffer) {
	std::cout << "Random Read did not read contents correctly" << std::endl;
	return 1;
      }
    }

    if (!diskfile.IsOpen()) {
      std::cout << "IsOpen failed 3" << std::endl;
      return 1;
    }

    diskfile.Close();
    if (diskfile.IsOpen()) {
      std::cout << "IsOpen failed 4" << std::endl;
      return 1;
    }

    // reopen!
    if (!diskfile.Open()) {
      std::cout << "Open failed 2" << std::endl;
      return 1;
    }
    if (!diskfile.IsOpen()) {
      std::cout << "IsOpen failed 5" << std::endl;
      return 1;
    }

    diskfile.Close();
    if (diskfile.IsOpen()) {
      std::cout << "IsOpen failed 6" << std::endl;
      return 1;
    }

    delete [] buffer;
  }


  {
    std::cout << "create input2.txt, move it to input3.txt, delete it." << std::endl;

    const char *input2_contents = "diskfile_test test3 input2.txt is longer";

    DiskFile diskfile(0);
    if (diskfile.IsOpen()) {
      std::cout << "IsOpen failed 1" << std::endl;
      return 1;
    }
    if (diskfile.Exists()) {
      std::cout << "Exists failed 1" << std::endl;
      return 1;
    }
    if (!diskfile.Create("input2.txt", strlen(input2_contents))) {
      std::cout << "Create failed" << std::endl;
      return 1;
    }
    if (!diskfile.IsOpen()) {
      std::cout << "IsOpen failed 2" << std::endl;
      return 1;
    }
    if (!diskfile.Exists()) {
      std::cout << "Exists failed 2" << std::endl;
      return 1;
    }
    if (diskfile.FileSize() != strlen(input2_contents)) {
      std::cout << "FileSize failed 1" << std::endl;
      return 1;
    }
    if (diskfile.FileName() != "input2.txt") {
      std::cout << "FileName failed 1" << std::endl;
      return 1;
    }
    if (!diskfile.Write(0, input2_contents, strlen(input2_contents))) {
      std::cout << "Write failed 1" << std::endl;
      return 1;
    }

    /*    // confirm write with read

    const size_t buffer_len = strlen(input2_contents)+1;  // for end-of-string
    u8 *buffer = new u8[buffer_len];
    // put end-of-string in buffer.
    buffer[buffer_len-1] = '\0';
    if (!diskfile.Read(0, buffer, buffer_len - 1)) {
      std::cout << "Read whole file returned false 1" << std::endl;
      return 1;
    }
    if (std::string(input2_contents) != (char *) buffer) {
      std::cout << "Read did not read contents correctly 1" << std::endl;
      return 1;
    }
    */

    diskfile.Close();
    if (diskfile.IsOpen()) {
      std::cout << "IsOpen failed 3" << std::endl;
      return 1;
    }

    // Rename from input2.txt to input3.txt
    if (!diskfile.Rename("input3.txt")) {
      std::cout << "Rename failed 1" << std::endl;
      return 1;
    }
    // C's remove returns 0 on success and non-0 on failure
    if (remove("input2.txt") == 0) {
      std::cout << "input2.txt exists after deletion!" << std::endl;
      return 1;
    }
    if (diskfile.FileName() != "input3.txt") {
      std::cout << "FileName failed 1" << std::endl;
      return 1;
    }
    if (!diskfile.Exists()) {
      std::cout << "Exists failed 3" << std::endl;
      return 1;
    }

    /*
    // read again
    if (!diskfile.Read(0, buffer, buffer_len - 1)) {
      std::cout << "Read whole file returned false 2" << std::endl;
      return 1;
    }
    if (std::string(input2_contents) != (char *) buffer) {
      std::cout << "Read did not read contents correctly 2" << std::endl;
      return 1;
    }
    */

    if (!diskfile.Delete()) {
      std::cout << "Delete failed 1" << std::endl;
      return 1;
    }
    if (diskfile.Exists()) {
      std::cout << "Exists failed 4" << std::endl;
      return 1;
    }

    // C's remove returns 0 on success and non-0 on failure
    if (remove("input3.txt") == 0) {
      std::cout << "input3.txt exists after deletion!" << std::endl;
      return 1;
    }
  }

  // NOTE: C++ does not have a generic function to remove directories.
  // So, this test does not create subdirectories.
  //
  // CreateParentDirectory()

  // random write + read
  {
    std::cout << "create input2.txt, write and read it." << std::endl;

    const char *input2_contents = "diskfile_test test3 input2.txt is longer";
    size_t buffer_len = strlen(input2_contents);

    srand(23461119);
    for (size_t blocksize = 1; blocksize < buffer_len; blocksize *=2) {
      { // scope for variables used in writing
	DiskFile diskfile(0);

	if (!diskfile.Create("input2.txt", strlen(input2_contents))) {
	  std::cout << "Create failed" << std::endl;
	  return 1;
	}

	int blockcount = (buffer_len + (blocksize - 1))/blocksize;
	int *blockorder = new int[blockcount];
	for (int i = 0; i < blockcount; i++)
	  blockorder[i] = i;
	// shuffle
	for (int i = 0; i < blockcount-1; i++) {
	  int other_index = (rand() % (blockcount-(i+1))) + 1;
	  int tmp = blockorder[other_index];
	  blockorder[other_index] = blockorder[i];
	  blockorder[i] = tmp;
	}
	// write blocks
	for (int i = 0; i < blockcount; i++) {
	  const u64 offset = blocksize*blockorder[i];
	  // Calculate actual bytes to write (last block may be smaller)
	  size_t write_len = (offset + blocksize > buffer_len) ? (buffer_len - offset) : blocksize;
	  if (!diskfile.Write(offset, input2_contents + offset, write_len)) {
	    std::cout << "Write failed 1" << std::endl;
	    delete [] blockorder;
	    return 1;
	  }
	}

	diskfile.Close();
	delete [] blockorder;
      }

      { // scope for variables used in reading.
	DiskFile diskfile(0);

	if (!diskfile.Open("input2.txt", strlen(input2_contents))) {
	  std::cout << "Open failed 1" << std::endl;
	  return 1;
	}

	// add one more char, for end-of-string
	u8 *buffer = new u8[buffer_len + 1];
	buffer[buffer_len] = '\0';

	if (!diskfile.Read(0, buffer, buffer_len)) {
	  std::cout << "Read whole file returned false 2" << std::endl;
	  return 1;
	}
	if (std::string(input2_contents) != (char *) buffer) {
	  std::cout << "Read did not read contents correctly 2" << std::endl;
	  return 1;
	}

	delete [] buffer;
      }

      if (remove("input2.txt") != 0) {
	std::cout << "input2.txt did not exist" << std::endl;
	return 1;
      }
    }
  }

  // delete test files using C++ function
  remove("input1.txt");

  return 0;
}


// test DiskFileMap
int test3() {
  std::ofstream input1;
  input1.open("input1.txt", std::ofstream::out | std::ofstream::binary);
  const char *input1_contents = "diskfile_test test3 input1.txt";
  input1 << input1_contents;
  input1.close();


  // Hard to screw up.  Except double insert?
  DiskFileMap dfm;

  if (dfm.Find("input1.txt") != NULL) {
    std::cout << "Find succeeded when it shouldn't have" << std::endl;
    return 1;
  }

  DiskFile df1(0);
  df1.Open("input1.txt");
  if (!dfm.Insert(&df1)) {
    std::cout << "Insert failed" << std::endl;
    return 1;
  }
  if (dfm.Find("input1.txt") != &df1) {
    std::cout << "Find failed when it shouldn't have" << std::endl;
    return 1;
  }

  DiskFile df2(0);
  df2.Open("input1.txt");
  if (dfm.Insert(&df2)) {
    std::cout << "Insert succeeded when it shouldn't have" << std::endl;
    return 1;
  }

  if (dfm.Find("input1.txt") != &df1) {
    std::cout << "Find failed when it shouldn't have 2" << std::endl;
    return 1;
  }

  dfm.Remove(&df1);

  if (dfm.Find("input1.txt") != NULL) {
    std::cout << "Find succeeded when it shouldn't have 2" << std::endl;
    return 1;
  }

  // delete test files using C++ function
  remove("input1.txt");

  return 0;
}

// test FileSizeCache
int test4() {
  std::ofstream input1;
  input1.open("input1.txt", std::ofstream::out | std::ofstream::binary);
  const char *input1_contents = "diskfile_test test3 input1.txt";
  input1 << input1_contents;
  input1.close();

  std::ofstream input2;
  input2.open("input2.txt", std::ofstream::out | std::ofstream::binary);
  const char *input2_contents = "diskfile_test test3 input2.txt is longer";
  input2 << input2_contents;
  input2.close();

  // should time this vs. DiskFile::FileSize()

  FileSizeCache cache;
  for (int i = 0; i < 1000; i++) {
    if (cache.get("input1.txt") != strlen(input1_contents)) {
      std::cout << "FileSizeCache failed" << std::endl;
      return 1;
    }
    if (cache.get("input2.txt") != strlen(input2_contents)) {
      std::cout << "FileSizeCache failed 2" << std::endl;
      return 1;
    }
  }

  // delete test files using C++ function
  remove("input1.txt");
  remove("input2.txt");

  return 0;
}


// test that we cannot create a file if one already exists.
int test5() {
  std::ofstream input1;
  input1.open("input1.txt", std::ofstream::out | std::ofstream::binary);
  const char *input1_contents = "diskfile_test test3 input1.txt";
  input1 << input1_contents;
  input1.close();

  DiskFile diskfile(0);
  if (diskfile.Create("input1.txt", strlen(input1_contents))) {
    std::cout << "Create succeeded when file already existed!" << std::endl;
    return 1;
  }

  // delete test files using C++ function
  remove("input1.txt");
  return 0;
}


// Testing Read()/Write() where length > maxlength
// To do this, the functions were modified to take
// maxlength as a parameter.  In production code,
// the default maxlength is like 2GB, which is too
// large for fast tests.
int test6() {
  const char *input1_contents = "diskfile_test test6 input1.txt";

  {
    DiskFile diskfile(0);
    if (!diskfile.Create("input1.txt", strlen(input1_contents))) {
      std::cout << "Create failed!" << std::endl;
      return 1;
    }

    if (!diskfile.Write(0, input1_contents, strlen(input1_contents), 2)) {
      std::cout << "Write failed 1" << std::endl;
      return 1;
    }

    diskfile.Close();
  }

  {
    DiskFile diskfile(0);

    if (!diskfile.Open("input1.txt")) {
      std::cout << "Open failed" << std::endl;
      return 1;
    }

    const size_t buffer_len = strlen(input1_contents)+1;  // for end-of-string
    std::unique_ptr<u8[]> buffer(new u8[buffer_len]);
    // put end-of-string in buffer.
    buffer[buffer_len-1] = '\0';

    if (!diskfile.Read(0, buffer.get(), buffer_len - 1, 2)) {
      std::cout << "Read whole file returned false" << std::endl;
      return 1;
    }

    if (std::string(input1_contents) != (char *) buffer.get()) {
      std::cout << "Read did not read contents correctly" << std::endl;
      std::cout << "read     \"" << buffer.get() << "\"" << std::endl;
      std::cout << "expected \"" << input1_contents << "\"" << std::endl;
      return 1;
    }

    diskfile.Close();

    remove("input1.txt");
  }


  const char *input2_contents = "diskfile_test test6 input2.txt is longer";

  // try again, writing mid-file with different maxlength.
  {
    DiskFile diskfile(0);
    if (!diskfile.Create("input2.txt", strlen(input2_contents))) {
      std::cout << "Create 2 failed." << std::endl;
      return 1;
    }

    size_t midpoint = strlen(input2_contents);
    if (!diskfile.Write(midpoint, input2_contents + midpoint, strlen(input2_contents) - midpoint, 3)) {
      std::cout << "Write failed 2" << std::endl;
      return 1;
    }
    if (!diskfile.Write(0, input2_contents, midpoint, 4)) {
      std::cout << "Write failed 3" << std::endl;
      return 1;
    }

    diskfile.Close();
  }


  {
    DiskFile diskfile(0);

    if (!diskfile.Open("input2.txt")) {
      std::cout << "Open failed" << std::endl;
      return 1;
    }

    const size_t buffer_len = strlen(input2_contents)+1;  // for end-of-string
    std::unique_ptr<u8[]> buffer(new u8[buffer_len]);
    // put end-of-string in buffer.
    buffer[buffer_len-1] = '\0';


    size_t midpoint = strlen(input2_contents) - 2;
    if (!diskfile.Read(midpoint, buffer.get() + midpoint, strlen(input2_contents) - midpoint, 4)) {
      std::cout << "Read second half of file returned false" << std::endl;
      return 1;
    }
    if (!diskfile.Read(0, buffer.get(), midpoint, 3)) {
      std::cout << "Read first half of file returned false" << std::endl;
      return 1;
    }

    if (std::string(input2_contents) != (char *) buffer.get()) {
      std::cout << "Read did not read contents correctly" << std::endl;
      std::cout << "read     \"" << buffer.get() << "\"" << std::endl;
      std::cout << "expected \"" << input2_contents << "\"" << std::endl;
      return 1;
    }

    diskfile.Close();

    remove("input2.txt");
  }

  return 0;
}


// test symlink handling in FindFiles
int test7() {
#ifndef _WIN32
  std::ofstream input1;
  input1.open("input1.txt", std::ofstream::out | std::ofstream::binary);
  const char *input1_contents = "diskfile_test test7 input1.txt";
  input1 << input1_contents;
  input1.close();

  if (0 != symlink("input1.txt", "input1_link.txt")) {
    std::cout << "Could not create symlink input1_link.txt" << std::endl;
    return 1;
  }
  if (0 != symlink("not_there", "dangling_link.txt")) {
    std::cout << "Could not create symlink dangling_link.txt" << std::endl;
    return 1;
  }

  // by default (followlinks=false) symlinks are not returned
  std::unique_ptr< std::list<std::string> > files = DiskFile::FindFiles(".", "input1_link.txt", false);
  if (files->size() != 0) {
    std::cout << "FindFiles returned symlink when followlinks=false" << std::endl;
    return 1;
  }

  // with followlinks=true a symlink to a file is returned
  files = DiskFile::FindFiles(".", "input1_link.txt", false, true);
  if (files->size() != 1 || *(files->begin()) != "." + fs + "input1_link.txt") {
    std::cout << "FindFiles failed to return followed symlink" << std::endl;
    return 1;
  }

  // dangling symlinks are never returned
  files = DiskFile::FindFiles(".", "dangling_link.txt", false, true);
  if (files->size() != 0) {
    std::cout << "FindFiles returned dangling symlink" << std::endl;
    return 1;
  }

  remove("input1.txt");
  remove("input1_link.txt");
  remove("dangling_link.txt");
#endif
  return 0;
}


// test OpenForUpdate
int test8() {
  const std::string contents = "0123456789abcdefghijklmnopqrstuvwxyz";

  auto cleanup = []() {
    remove("input1.txt");
    remove("input1_link.txt");
    remove("input1_hardlink.txt");
  };
  auto fail = [&](const char *message) {
    std::cout << message << std::endl;
    cleanup();
    return 1;
  };

  // Set a file's modification time back by 100 seconds
  auto backdate = [](const char *name) {
#ifdef _WIN32
    HANDLE h = ::CreateFileA(name, FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             NULL, OPEN_EXISTING, 0, NULL);
    if (h == INVALID_HANDLE_VALUE)
      return false;
    FILETIME written;
    bool set = ::GetFileTime(h, NULL, NULL, &written);
    if (set) {
      const u64 time = (((u64)written.dwHighDateTime << 32) | written.dwLowDateTime) - 1000000000;
      written.dwHighDateTime = (DWORD)(time >> 32);
      written.dwLowDateTime = (DWORD)time;
      set = ::SetFileTime(h, NULL, NULL, &written);
    }
    ::CloseHandle(h);
    return set;
#else
    struct stat st;
    if (0 != stat(name, &st))
      return false;
    struct utimbuf times;
    times.actime = st.st_atime;
    times.modtime = st.st_mtime - 100;
    return 0 == utime(name, &times);
#endif
  };

  // OpenForUpdate takes the name and size Open was given
  auto refused = [](const char *name, u64 size) {
    DiskFile diskfile(0);
    diskfile.Open(name, size);
    diskfile.Close();
    return !diskfile.OpenForUpdate();
  };

  remove("input1.txt");
  {
    std::ofstream input1("input1.txt", std::ofstream::binary);
    input1 << contents;
  }

  {
    DiskFile diskfile(0);
    if (!diskfile.Open("input1.txt"))
      return fail("Open failed");
    diskfile.Close();

    if (!diskfile.OpenForUpdate())
      return fail("OpenForUpdate failed");

    // A write, a read elsewhere, then a write which follows on from the first
    u8 buffer[4];
    if (!diskfile.Write(4, "WXYZ", 4)
        || !diskfile.Read(20, buffer, 4)
        || !diskfile.Write(8, "wxyz", 4))
      return fail("Read or Write after OpenForUpdate failed");

    if (!diskfile.Read(4, buffer, 4) || 0 != memcmp(buffer, "WXYZ", 4))
      return fail("Read did not see what was written");

    diskfile.Close();
  }

  {
    std::string expected = contents;
    expected.replace(4, 8, "WXYZwxyz");

    std::ifstream input1("input1.txt", std::ifstream::binary);
    std::string actual((std::istreambuf_iterator<char>(input1)), std::istreambuf_iterator<char>());
    if (actual != expected)
      return fail("file contents wrong after update");
  }

  if (!refused("definitely_not_here", 0) || DiskFile::FileExists("definitely_not_here"))
    return fail("OpenForUpdate of a missing file succeeded");

  if (!refused("input1.txt", contents.size() + 1))
    return fail("OpenForUpdate with a stale size succeeded");

  {
    DiskFile diskfile(0);
    if (!diskfile.Open("input1.txt"))
      return fail("Open failed");
    diskfile.Close();

    if (!backdate("input1.txt"))
      return fail("could not change the modification time of input1.txt");

    if (diskfile.OpenForUpdate()) {
      diskfile.Close();
      return fail("OpenForUpdate of a file changed since Open succeeded");
    }
  }

#ifndef _WIN32
  if (0 != symlink("input1.txt", "input1_link.txt") || !refused("input1_link.txt", contents.size()))
    return fail("OpenForUpdate of a symlink succeeded");

  if (0 != link("input1.txt", "input1_hardlink.txt") || !refused("input1.txt", contents.size()))
    return fail("OpenForUpdate of a hard-linked file succeeded");
#else
  // Only where the test may make a symbolic link
  if (::CreateSymbolicLinkW(L"input1_link.txt", L"input1.txt", SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE)
      && !refused("input1_link.txt", contents.size()))
    return fail("OpenForUpdate of a symlink succeeded");

  if (!::CreateHardLinkW(L"input1_hardlink.txt", L"input1.txt", NULL) || !refused("input1.txt", contents.size()))
    return fail("OpenForUpdate of a hard-linked file succeeded");
#endif

  cleanup();
  return 0;
}

// A file under the basepath, whatever its case on Windows
int test9() {
  const std::string root = DiskFile::GetCanonicalPathname("test9_dir") + fs;

  struct Case {
    std::string basepath;
    std::string filename;
    bool under;
  };
  const Case same[] = {
    {root + "Dir" + fs, root + "Dir" + fs + "a.txt", true},
    {root + "Dir" + fs, root + "Dir" + fs + "Sub" + fs + "a.txt", true},
    {root + "Dir" + fs, root + "Dir2" + fs + "a.txt", false},
    {root + "Dir" + fs, root + "dir2" + fs + "a.txt", false},
    {root + "Dir" + fs, root + "a.txt", false},
    {root + "Dir" + fs, root + "Other" + fs + "Dir" + fs + "a.txt", false},
  };
  for (const Case &c : same) {
    std::string filename = c.filename;
    if (DiskFile::IsUnderBasePath(c.basepath, filename) != c.under || filename != c.filename) {
      std::cout << "IsUnderBasePath failed for " << c.filename << " in " << c.basepath << std::endl;
      return 1;
    }
  }

#ifdef _WIN32
  const wchar_t * const directories[] = {
    L"test9_dir", L"test9_dir\\Dir", L"test9_dir\\\u00c9t\u00e9", L"test9_dir\\\u023a",
    L"test9_dir\\Twins", L"test9_dir\\Twins\\Dir", L"test9_dir\\Twins\\dir",
  };
  const size_t count = sizeof(directories) / sizeof(directories[0]);
  auto cleanup = [&]() {
    for (size_t i = count; i-- > 0;)
      ::RemoveDirectoryW(directories[i]);
  };

  cleanup();
  for (size_t i = 0; i < 5; i++)
    ::CreateDirectoryW(directories[i], NULL);
#endif

  // The last pair is two bytes in one case and three in the other
  const std::string cased[][2] = {
    {"Dir", "dIR"},
    {"\xc3\x89t\xc3\xa9", "\xc3\xa9T\xc3\x89"},
    {"\xc8\xba", "\xe2\xb1\xa5"},
  };
  for (const auto &names : cased) {
    for (int i = 0; i < 2; i++) {
      const std::string basepath = root + names[i] + fs;
      const std::string given = root + names[1 - i] + fs + "Sub" + fs + "a.txt";
      std::string filename = given;
#ifdef _WIN32
      const bool under = true;
      const std::string expected = basepath + "Sub" + fs + "a.txt";
#else
      const bool under = false;
      const std::string expected = given;
#endif
      if (DiskFile::IsUnderBasePath(basepath, filename) != under || filename != expected) {
        std::cout << "IsUnderBasePath gave " << filename << " for " << given << " in " << basepath << std::endl;
        return 1;
      }
    }
  }

#ifdef _WIN32
  // Different directories, where the system can tell them apart by case
  if (0 != system("fsutil.exe file setCaseSensitiveInfo test9_dir\\Twins enable >NUL 2>&1") ||
      !::CreateDirectoryW(directories[5], NULL) || !::CreateDirectoryW(directories[6], NULL)) {
    std::cout << "test9 skipped directories which differ only in case" << std::endl;
  } else {
    const std::string given = root + "Twins" + fs + "Dir" + fs + "a.txt";
    std::string filename = given;
    if (DiskFile::IsUnderBasePath(root + "Twins" + fs + "dir" + fs, filename) || filename != given) {
      std::cout << "IsUnderBasePath took " << given << " for " << filename << std::endl;
      return 1;
    }
  }
  cleanup();
#endif

  return 0;
}

// A large file has its final length after writing only the start, even on a
// filesystem which cannot reserve space. Unwritten bytes must read as zero.
int test10() {
  const std::string name = "diskfile_test10.bin";
  const u64 size = 1024 * 1024;
  const char marker[] = "head";
  remove(name.c_str());

  DiskFile file;
  if (!file.Create(name, size)) {
    std::cerr << "Could not create the large file" << std::endl;
    return 1;
  }

  bool ok = file.Write(0, marker, sizeof(marker));
  file.Close();

  if (ok && DiskFile::GetFileSize(name) == size && file.Open(name, size)) {
    char first[sizeof(marker)] = {};
    char last = 1;
    ok = file.Read(0, first, sizeof(first)) && memcmp(first, marker, sizeof(first)) == 0 &&
         file.Read(size - 1, &last, 1) && last == 0;
    file.Close();
  } else {
    ok = false;
  }

  remove(name.c_str());
  if (!ok)
    std::cerr << "Unexpected length or contents of the large file" << std::endl;
  return ok ? 0 : 1;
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

  std::cout << "SUCCESS: diskfile_test complete." << std::endl;

  return 0;
}
