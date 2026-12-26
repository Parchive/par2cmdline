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

#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <par2/libpar2.h>
#include <par2/storage.h>

#include "libpar2internal.h"
#include "md5.h"

using namespace par2;

namespace
{

const size_t BLOCKSIZE = 4096;

// The bytes of one file a MemoryStorage holds
struct MemoryEntry
{
  std::mutex mutex;
  std::vector<char> data;
};

class MemoryStorage;

class MemoryFile : public StorageFile
{
public:
  MemoryFile(MemoryStorage &storage, std::string name, std::shared_ptr<MemoryEntry> entry)
    : storage(storage), name(std::move(name)), entry(std::move(entry)) {}

  u64 Size() const override
  {
    std::lock_guard<std::mutex> lock(entry->mutex);
    return entry->data.size();
  }

  bool Read(u64 offset, void *buffer, size_t length, std::string &reason) override;
  bool Write(u64 offset, const void *buffer, size_t length, std::string &reason) override;

private:
  MemoryStorage &storage;
  std::string name;
  std::shared_ptr<MemoryEntry> entry;
};

// Holds the files named to it, in memory, and counts what it is asked
class MemoryStorage : public Storage
{
public:
  // Hold the file of that name with that content
  void Put(const std::string &name, const std::string &content)
  {
    std::lock_guard<std::mutex> lock(mutex);
    held.insert(name);
    auto entry = std::make_shared<MemoryEntry>();
    entry->data.assign(content.begin(), content.end());
    files[name] = entry;
  }

  // Hold the file of that name without it existing yet
  void HoldMissing(const std::string &name)
  {
    std::lock_guard<std::mutex> lock(mutex);
    held.insert(name);
    files.erase(name);
  }

  std::string Content(const std::string &name)
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto file = files.find(name);
    if (file == files.end())
      return std::string();
    std::lock_guard<std::mutex> entrylock(file->second->mutex);
    return std::string(file->second->data.begin(), file->second->data.end());
  }

  bool Holds(const std::string &name) override
  {
    if (throwing)
      throw std::runtime_error("the storage threw");
    ++holds;
    std::lock_guard<std::mutex> lock(mutex);
    return held.count(name) != 0;
  }

  std::unique_ptr<StorageFile> Open(const std::string &name, std::string &reason) override
  {
    ++opens;
    std::lock_guard<std::mutex> lock(mutex);
    opened.push_back(name);
    if (!openfailure.empty())
    {
      reason = openfailure;
      return nullptr;
    }
    auto file = files.find(name);
    if (file == files.end())
      return nullptr;
    return std::unique_ptr<StorageFile>(new MemoryFile(*this, name, file->second));
  }

  std::unique_ptr<StorageFile> Create(const std::string &name, u64 size, std::string &reason) override
  {
    ++creates;
    std::lock_guard<std::mutex> lock(mutex);
    created.push_back(std::make_pair(name, size));
    if (!createfailure.empty())
    {
      reason = createfailure;
      return nullptr;
    }
    auto entry = std::make_shared<MemoryEntry>();
    entry->data.resize((size_t)size);
    files[name] = entry;
    return std::unique_ptr<StorageFile>(new MemoryFile(*this, name, entry));
  }

  std::mutex mutex;
  std::set<std::string> held;
  std::map<std::string, std::shared_ptr<MemoryEntry> > files;
  std::vector<std::string> opened;
  std::vector<std::pair<std::string, u64> > created;

  std::string openfailure;               // Open fails with this reason when it is set
  std::string readfailure;               // Read fails with this reason when it is set
  std::string createfailure;             // Create fails with this reason when it is set
  std::string writefailure;              // Write fails with this reason when it is set
  std::atomic<bool> corrupting{false};   // Write changes a byte of what it writes while this is set
  std::atomic<bool> throwing{false};     // Holds throws while this is set

  std::atomic<u32> holds{0};
  std::atomic<u32> opens{0};
  std::atomic<u32> creates{0};
  std::atomic<u32> reads{0};
  std::atomic<u32> writes{0};

  std::map<std::string, std::set<u64> > written;   // The blocks each file was written in
  std::map<std::string, u32> readsof;              // How often each file was read

  u32 ReadsOf(const std::string &name)
  {
    std::lock_guard<std::mutex> lock(mutex);
    return readsof[name];
  }

  std::set<u64> Written(const std::string &name)
  {
    std::lock_guard<std::mutex> lock(mutex);
    return written[name];
  }
};

bool MemoryFile::Read(u64 offset, void *buffer, size_t length, std::string &reason)
{
  ++storage.reads;
  {
    std::lock_guard<std::mutex> lock(storage.mutex);
    ++storage.readsof[name];
    if (!storage.readfailure.empty())
    {
      reason = storage.readfailure;
      return false;
    }
  }

  std::lock_guard<std::mutex> lock(entry->mutex);
  memset(buffer, 0, length);
  if (offset < entry->data.size())
    memcpy(buffer, entry->data.data() + offset, (size_t)std::min<u64>(length, entry->data.size() - offset));
  return true;
}

bool MemoryFile::Write(u64 offset, const void *buffer, size_t length, std::string &reason)
{
  ++storage.writes;
  {
    std::lock_guard<std::mutex> lock(storage.mutex);
    for (u64 block = offset / BLOCKSIZE; block * BLOCKSIZE < offset + length; ++block)
      storage.written[name].insert(block);
    if (!storage.writefailure.empty())
    {
      reason = storage.writefailure;
      return false;
    }
  }

  std::lock_guard<std::mutex> lock(entry->mutex);
  if (offset + length > entry->data.size())
  {
    reason = "past the end";
    return false;
  }
  memcpy(entry->data.data() + offset, buffer, length);
  if (storage.corrupting && length > 0)
    entry->data[(size_t)offset] ^= 0x01;
  return true;
}

std::string Content(int seed, size_t size)
{
  std::string content;
  content.reserve(size);
  for (size_t i = 0; i < size; ++i)
    content.push_back((char)(i * (31 + seed) + i / 256 + i / 4099 + seed * 7));
  return content;
}

void WriteFile(const std::string &name, const std::string &content)
{
  std::ofstream file(name.c_str(), std::ofstream::out | std::ofstream::binary);
  file << content;
}

std::string ReadFile(const std::string &name)
{
  std::ifstream file(name.c_str(), std::ifstream::in | std::ifstream::binary);
  return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

bool Exists(const std::string &name)
{
  std::ifstream file(name.c_str());
  return file.good();
}

// A set of data files, created on disk and then taken off it
class TestSet
{
public:
  TestSet(const std::string &prefix, const std::vector<size_t> &sizes, const u32 recovery)
    : prefix(prefix)
  {
    Clean();

    for (size_t i = 0; i < sizes.size(); ++i)
    {
      names.push_back(prefix + "_" + std::to_string(i) + ".data");
      contents.push_back(Content((int)i + 1, sizes[i]));
      WriteFile(names.back(), contents.back());
    }

    Par2Creator creator("");
    creator.SetSourceFiles(names);
    creator.SetBlockSize(BLOCKSIZE);
    creator.SetRecoveryBlockCount(recovery);
    created = creator.Create(prefix);

    for (const auto &name : names)
      std::remove(name.c_str());
  }

  ~TestSet() { Clean(); }

  std::string Par2File() const { return prefix + ".par2"; }

  // Hold every data file in storage
  void Store(MemoryStorage &storage) const
  {
    for (size_t i = 0; i < names.size(); ++i)
      storage.Put(names[i], contents[i]);
  }

  u32 Blocks(size_t i) const { return (u32)((contents[i].size() + BLOCKSIZE - 1) / BLOCKSIZE); }

  std::string prefix;
  std::vector<std::string> names;
  std::vector<std::string> contents;
  Result created;

private:
  void Clean()
  {
    for (int i = 0; i < 8; ++i)
    {
      std::string name = prefix + "_" + std::to_string(i) + ".data";
      std::remove(name.c_str());
      std::remove((name + ".1").c_str());
    }
    std::remove((prefix + ".par2").c_str());
    std::remove((prefix + "_extra.data").c_str());
    for (int first = 0; first < 64; ++first)
      for (int count = 1; count <= 64; ++count)
        std::remove((prefix + ".vol" + std::to_string(first) + "+" + std::to_string(count) + ".par2").c_str());
  }
};

// Every file the observer was told about
class Reports : public Par2Observer
{
public:
  void OnFileDone(Phase phase, const Par2FileResult &result) override
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (phase == phScanning)
      files.push_back(result);
  }

  std::mutex mutex;
  std::vector<Par2FileResult> files;
};

std::shared_ptr<MemoryStorage> NewStorage()
{
  return std::make_shared<MemoryStorage>();
}

std::unique_ptr<Par2Verifier> NewVerifier(const std::shared_ptr<MemoryStorage> &storage, const u32 threads)
{
  Backends backends;
  backends.storage = storage;
  std::unique_ptr<Par2Verifier> verifier(new Par2Verifier("", backends));
  verifier->SetThreadCounts(threads, threads);
  return verifier;
}

#define CHECK(condition, message)                                       \
  do {                                                                  \
    if (!(condition)) {                                                 \
      std::cerr << message << " (" << #condition << ")" << std::endl;   \
      return 1;                                                         \
    }                                                                   \
  } while (0)

// Stored files whose blocks are all known present verify complete unread
int test1(const u32 threads)
{
  TestSet set("storage_test1", {5 * BLOCKSIZE + 100, 3 * BLOCKSIZE}, 2);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  auto storage = NewStorage();
  set.Store(*storage);

  auto verifier = NewVerifier(storage, threads);
  CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

  for (size_t i = 0; i < set.names.size(); ++i)
    CHECK(verifier->SetKnownBlocks(set.names[i], std::vector<KnownBlock>(set.Blocks(i), kbPresent)),
          "SetKnownBlocks refused " << set.names[i]);

  const Result result = verifier->Verify();
  CHECK(result == eSuccess, "verifying returned " << result);
  CHECK(storage->reads == 0, "verifying read " << storage->reads << " times");

  Par2VerifyResult numbers;
  CHECK(verifier->GetVerifyResult(&numbers), "no verify result");
  CHECK(numbers.completefilecount == 2, "complete files " << numbers.completefilecount);

  return 0;
}


bool EndsWith(const std::string &text, const std::string &end)
{
  return text.size() > end.size() && 0 == text.compare(text.size() - end.size(), end.size(), end);
}

// Flip one byte of a stored file
void Damage(MemoryStorage &storage, const std::string &name, const size_t offset)
{
  std::lock_guard<std::mutex> lock(storage.mutex);
  auto &entry = *storage.files[name];
  std::lock_guard<std::mutex> entrylock(entry.mutex);
  entry.data[offset] ^= 0x5a;
}

// Stored files with nothing known verify complete, read only through storage
int test2(const u32 threads)
{
  TestSet set("storage_test2", {5 * BLOCKSIZE + 100, 3 * BLOCKSIZE}, 2);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  auto storage = NewStorage();
  set.Store(*storage);

  Reports reports;
  auto verifier = NewVerifier(storage, threads);
  verifier->SetObserver(&reports);
  CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

  const Result result = verifier->Verify();
  CHECK(result == eSuccess, "verifying returned " << result);
  CHECK(storage->reads > 0, "nothing was read through storage");
  CHECK(storage->holds == 2, "Holds was asked " << storage->holds << " times");
  CHECK(storage->opens == 2, "Open was asked " << storage->opens << " times");
  for (const auto &name : set.names)
    CHECK(!Exists(name), name << " is on disk");

  CHECK(reports.files.size() == 2, reports.files.size() << " files were reported");
  for (const auto &file : reports.files)
  {
    CHECK(file.target && file.exists && file.complete, file.filename << " was not reported whole");
    CHECK(EndsWith(file.localfilename, file.filename), file.localfilename << " is not where " << file.filename << " belongs");
  }

  return 0;
}

// Damaged and missing stored files count as on disk, and GetFoundBlocks agrees
int test3(const u32 threads)
{
  TestSet set("storage_test3", {6 * BLOCKSIZE, 3 * BLOCKSIZE}, 5);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  auto storage = NewStorage();
  storage->Put(set.names[0], set.contents[0]);
  storage->HoldMissing(set.names[1]);
  Damage(*storage, set.names[0], 2 * BLOCKSIZE + 17);

  auto verifier = NewVerifier(storage, threads);
  CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

  const Result result = verifier->Verify();
  CHECK(result == eRepairPossible, "verifying returned " << result);

  Par2VerifyResult numbers;
  CHECK(verifier->GetVerifyResult(&numbers), "no verify result");
  CHECK(numbers.completefilecount == 0, "complete files " << numbers.completefilecount);
  CHECK(numbers.damagedfilecount == 1, "damaged files " << numbers.damagedfilecount);
  CHECK(numbers.missingfilecount == 1, "missing files " << numbers.missingfilecount);
  CHECK(numbers.availableblockcount == 5, "available blocks " << numbers.availableblockcount);
  CHECK(numbers.missingblockcount == 4, "missing blocks " << numbers.missingblockcount);

  std::vector<bool> found;
  CHECK(verifier->GetFoundBlocks(set.names[0], &found), "no found blocks for the damaged file");
  const std::vector<bool> expected = {true, true, false, true, true, true};
  CHECK(found == expected, "the found blocks are wrong");
  CHECK(!verifier->GetFoundBlocks(set.names[1], &found), "found blocks for the missing file");

  return 0;
}

// A stored file which does not exist is missing, whatever is on disk
int test4(const u32 threads)
{
  TestSet set("storage_test4", {4 * BLOCKSIZE, 2 * BLOCKSIZE}, 6);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  auto storage = NewStorage();
  storage->HoldMissing(set.names[0]);
  storage->Put(set.names[1], set.contents[1]);

  // Its content on disk at its own path, given as an extra file
  WriteFile(set.names[0], set.contents[0]);

  Reports reports;
  auto verifier = NewVerifier(storage, threads);
  verifier->SetObserver(&reports);
  CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

  Result result = verifier->Verify({set.names[0]});
  CHECK(result == eRepairPossible, "verifying returned " << result);

  Par2VerifyResult numbers;
  CHECK(verifier->GetVerifyResult(&numbers), "no verify result");
  CHECK(numbers.missingfilecount == 1, "missing files " << numbers.missingfilecount);
  CHECK(numbers.availableblockcount == 2, "available blocks " << numbers.availableblockcount);

  for (const auto &file : reports.files)
    CHECK(file.target || !EndsWith(file.localfilename, set.names[0]), "the file at the stored file's path was scanned");
  CHECK(ReadFile(set.names[0]) == set.contents[0], "the file at the stored file's path changed");

  // A whole copy under another name gives its blocks, but is not the file
  std::remove(set.names[0].c_str());
  WriteFile(set.prefix + "_extra.data", set.contents[0]);

  result = verifier->Verify({set.prefix + "_extra.data"});
  CHECK(result == eRepairPossible, "verifying with a copy returned " << result);
  CHECK(verifier->GetVerifyResult(&numbers), "no verify result");
  CHECK(numbers.renamedfilecount == 0, "renamed files " << numbers.renamedfilecount);
  CHECK(numbers.missingfilecount == 1, "missing files " << numbers.missingfilecount);
  CHECK(numbers.availableblockcount == 6, "available blocks " << numbers.availableblockcount);

  return 0;
}

// Stored and disk files verify side by side
int test5(const u32 threads)
{
  TestSet set("storage_test5", {4 * BLOCKSIZE, 3 * BLOCKSIZE + 5}, 3);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  auto storage = NewStorage();
  storage->Put(set.names[0], set.contents[0]);
  std::string damaged = set.contents[1];
  damaged[BLOCKSIZE + 3] ^= 1;
  WriteFile(set.names[1], damaged);

  auto verifier = NewVerifier(storage, threads);
  CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

  Result result = verifier->Verify();
  CHECK(result == eRepairPossible, "verifying returned " << result);
  CHECK(storage->opens == 1, "Open was asked " << storage->opens << " times");
  CHECK(storage->opened.size() == 1 && storage->opened[0] == set.names[0], "Open was asked for the wrong file");

  Par2VerifyResult numbers;
  CHECK(verifier->GetVerifyResult(&numbers), "no verify result");
  CHECK(numbers.completefilecount == 1, "complete files " << numbers.completefilecount);
  CHECK(numbers.damagedfilecount == 1, "damaged files " << numbers.damagedfilecount);
  CHECK(numbers.availableblockcount == 7, "available blocks " << numbers.availableblockcount);

  WriteFile(set.names[1], set.contents[1]);
  result = verifier->Verify();
  CHECK(result == eSuccess, "verifying the restored disk file returned " << result);

  return 0;
}

// VerifyFile at a stored file's path scans it through storage
int test6(const u32 threads)
{
  TestSet set("storage_test6", {4 * BLOCKSIZE, 2 * BLOCKSIZE}, 2);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  auto storage = NewStorage();
  set.Store(*storage);

  auto verifier = NewVerifier(storage, threads);
  CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

  Result result = verifier->VerifyFile(set.names[0]);
  CHECK(result == eRepairPossible, "scanning the first file returned " << result);
  CHECK(storage->reads > 0, "nothing was read through storage");
  result = verifier->VerifyFile(set.names[1]);
  CHECK(result == eSuccess, "scanning the second file returned " << result);
  CHECK(storage->opens == 2, "Open was asked " << storage->opens << " times");

  return 0;
}

// Data skipping and rename-only matching are refused with a stored file
int test7(const u32 threads)
{
  TestSet set("storage_test7", {4 * BLOCKSIZE}, 2);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  for (int option = 0; option < 2; ++option)
  {
    auto storage = NewStorage();
    set.Store(*storage);

    auto verifier = NewVerifier(storage, threads);
    if (option == 0)
      verifier->SetDataSkipping(true);
    else
      verifier->SetRenameOnly(true);
    CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

    const Result result = verifier->Verify();
    CHECK(result == eInvalidCommandLineArguments, "verifying with option " << option << " returned " << result);

    Par2Error error;
    CHECK(verifier->GetLastError(&error) && error.code == ecStorageUnsupported, "the error is not ecStorageUnsupported");
    CHECK(error.message.find(option == 0 ? "skipping" : "Rename-only") != std::string::npos, "the error does not name the option: " << error.message);
    CHECK(storage->reads == 0, "a refused verify read the file");

    if (option == 0)
    {
      const Result scanned = verifier->VerifyFile(set.names[0]);
      CHECK(scanned == eInvalidCommandLineArguments, "scanning with data skipping returned " << scanned);
      CHECK(storage->reads == 0, "a refused scan read the file");
    }
  }

  return 0;
}

// Storage failures give the file-error codes with the reason and the name
int test8(const u32 threads)
{
  TestSet set("storage_test8", {4 * BLOCKSIZE}, 2);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  {
    auto storage = NewStorage();
    set.Store(*storage);
    storage->openfailure = "the volume is offline";

    auto verifier = NewVerifier(storage, threads);
    CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

    const Result result = verifier->Verify();
    CHECK(result == eRepairNotPossible, "verifying with a failing Open returned " << result);

    Par2Error error;
    CHECK(verifier->GetLastError(&error) && error.code == ecFileOpenFailed, "a failing Open is not ecFileOpenFailed");
    CHECK(error.message.find("the volume is offline") != std::string::npos, "the reason is missing: " << error.message);
    CHECK(error.message.find(set.names[0]) != std::string::npos, "the name is missing: " << error.message);
  }

  {
    auto storage = NewStorage();
    set.Store(*storage);
    storage->readfailure = "the disk went away";

    auto verifier = NewVerifier(storage, threads);
    CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

    const Result result = verifier->Verify();
    CHECK(result == eFileIOError, "verifying with a failing Read returned " << result);

    Par2Error error;
    CHECK(verifier->GetLastError(&error) && error.code == ecFileReadFailed, "a failing Read is not ecFileReadFailed");
    CHECK(error.message.find("the disk went away") != std::string::npos, "the reason is missing: " << error.message);
    CHECK(error.message.find(set.names[0]) != std::string::npos, "the name is missing: " << error.message);
  }

  {
    auto storage = NewStorage();
    set.Store(*storage);
    storage->throwing = true;

    auto verifier = NewVerifier(storage, threads);
    CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

    const Result result = verifier->Verify();
    CHECK(result == eLogicError, "verifying with a throwing storage returned " << result);

    Par2Error error;
    CHECK(verifier->GetLastError(&error) && error.code == ecInternalError, "a throwing storage is not ecInternalError");
  }

  return 0;
}

// A damaged stored file is repaired in place, writing only its damaged block
int test9(const u32 threads)
{
  TestSet set("storage_test9", {4 * BLOCKSIZE, 2 * BLOCKSIZE + 300}, 4);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  auto storage = NewStorage();
  set.Store(*storage);
  Damage(*storage, set.names[1], BLOCKSIZE + 10);

  auto verifier = NewVerifier(storage, threads);
  CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

  Result result = verifier->Verify();
  CHECK(result == eRepairPossible, "verifying returned " << result);

  result = verifier->Repair();
  CHECK(result == eSuccess, "repairing returned " << result);
  CHECK(storage->Content(set.names[0]) == set.contents[0], "the intact stored file changed");
  CHECK(storage->Content(set.names[1]) == set.contents[1], "the damaged stored file was not repaired");
  CHECK(storage->creates == 0, "the repair created a file");
  CHECK(storage->Written(set.names[1]) == std::set<u64>{1}, "the repair wrote more than the damaged block");
  CHECK(storage->Written(set.names[0]).empty(), "the repair wrote to the intact file");

  CHECK(verifier->GetRenamedFiles().empty(), "the repair renamed a file");
  CHECK(verifier->GetBackupFiles().empty(), "the repair made a backup");
  for (const auto &name : set.names)
    CHECK(!Exists(name) && !Exists(name + ".1"), "the repair wrote " << name << " to disk");

  return 0;
}

// Without in-place repair, a stored file is still repaired in place and a disk
// file beside it gets a new copy and a backup
int test10(const u32 threads)
{
  TestSet set("storage_test10", {4 * BLOCKSIZE, 3 * BLOCKSIZE}, 4);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  auto storage = NewStorage();
  storage->Put(set.names[0], set.contents[0]);
  Damage(*storage, set.names[0], 2 * BLOCKSIZE);
  std::string damaged = set.contents[1];
  damaged[5] ^= 1;
  WriteFile(set.names[1], damaged);

  auto verifier = NewVerifier(storage, threads);
  verifier->SetInPlaceRepair(false);
  CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

  Result result = verifier->Verify();
  CHECK(result == eRepairPossible, "verifying returned " << result);

  result = verifier->Repair();
  CHECK(result == eSuccess, "repairing returned " << result);
  CHECK(storage->Content(set.names[0]) == set.contents[0], "the stored file was not repaired");
  CHECK(storage->Written(set.names[0]) == std::set<u64>{2}, "the stored file was not repaired in place");
  CHECK(storage->creates == 0, "the repair created a stored file");
  CHECK(ReadFile(set.names[1]) == set.contents[1], "the disk file was not repaired");
  CHECK(ReadFile(set.names[1] + ".1") == damaged, "the disk file was not backed up");

  const std::vector<std::string> backups = verifier->GetBackupFiles();
  CHECK(backups.size() == 1 && EndsWith(backups[0], set.names[1] + ".1"), "the backups are wrong");

  return 0;
}

// A missing stored file is created and written whole, and one known to hold
// none of its blocks is written whole without being read
int test11(const u32 threads)
{
  TestSet set("storage_test11", {3 * BLOCKSIZE + 7, 2 * BLOCKSIZE, 2 * BLOCKSIZE}, 6);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  auto storage = NewStorage();
  storage->HoldMissing(set.names[0]);
  storage->Put(set.names[1], std::string(set.contents[1].size(), '\0'));
  storage->Put(set.names[2], set.contents[2]);

  auto verifier = NewVerifier(storage, threads);
  CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");
  CHECK(verifier->SetKnownBlocks(set.names[1], std::vector<KnownBlock>(set.Blocks(1), kbMissing)),
        "SetKnownBlocks refused " << set.names[1]);

  Result result = verifier->Verify();
  CHECK(result == eRepairPossible, "verifying returned " << result);

  result = verifier->Repair(false);
  CHECK(result == eSuccess, "repairing returned " << result);
  CHECK(storage->created.size() == 1 && storage->created[0].first == set.names[0]
        && storage->created[0].second == set.contents[0].size(), "Create was not asked for the missing file at its size");
  CHECK(storage->Content(set.names[0]) == set.contents[0], "the missing file was not rebuilt");
  CHECK(storage->Content(set.names[1]) == set.contents[1], "the file known missing was not rebuilt");
  CHECK(storage->Written(set.names[1]) == (std::set<u64>{0, 1}), "the file known missing was not written whole");
  CHECK(storage->ReadsOf(set.names[1]) == 0, "the file known missing was read");
  for (const auto &name : set.names)
    CHECK(!Exists(name), "the repair wrote " << name << " to disk");

  return 0;
}

// Blocks of stored files found only in a disk extra file are copied into them
int test12(const u32 threads)
{
  TestSet set("storage_test12", {4 * BLOCKSIZE, 3 * BLOCKSIZE}, 1);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  auto storage = NewStorage();
  storage->HoldMissing(set.names[0]);
  std::string damaged = set.contents[1];
  for (size_t i = 0; i < damaged.size(); i += BLOCKSIZE)
    damaged[i] ^= 1;
  storage->Put(set.names[1], damaged);

  const std::string extra = set.prefix + "_extra.data";
  const std::string extracontent = set.contents[1].substr(BLOCKSIZE) + set.contents[0];
  WriteFile(extra, extracontent);

  auto verifier = NewVerifier(storage, threads);
  CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

  Result result = verifier->Verify({extra});
  CHECK(result == eRepairPossible, "verifying returned " << result);

  result = verifier->Repair();
  CHECK(result == eSuccess, "repairing returned " << result);
  CHECK(storage->Content(set.names[0]) == set.contents[0], "the missing file was not copied from the extra file");
  CHECK(storage->Content(set.names[1]) == set.contents[1], "the damaged file was not repaired");
  CHECK(ReadFile(extra) == extracontent, "the extra file changed");
  for (const auto &name : set.names)
    CHECK(!Exists(name), "the repair wrote " << name << " to disk");

  return 0;
}

// Change the whole-file hash each description packet in a PAR2 file records,
// keeping the packets valid
void ForgeHashFull(const std::string &par2file)
{
  std::string data = ReadFile(par2file);
  const std::string type("PAR 2.0\0FileDesc", 16);

  for (size_t at = data.find(type); at != std::string::npos; at = data.find(type, at + 1))
  {
    const size_t packet = at - 48;
    u64 length = 0;
    for (int i = 7; i >= 0; --i)
      length = (length << 8) | (unsigned char)data[packet + 8 + i];

    data[packet + 64 + 16] ^= 0x01;

    MD5Context context;
    context.Update(&data[packet + 32], (size_t)length - 32);
    MD5Hash hash;
    context.Final(hash);
    memcpy(&data[packet + 16], &hash, sizeof(hash));
  }

  WriteFile(par2file, data);
}

// Check a repair failed for name with ecNotRepairableInPlace, writing nothing
int RefusedInPlace(Par2Verifier &verifier, MemoryStorage &storage, const std::string &name,
                   const std::string &reason, const std::string &content)
{
  Par2Error error;
  Result result = verifier.Verify();
  CHECK(result == eRepairPossible, "verifying " << name << " returned " << result
        << (verifier.GetLastError(&error) ? ": " + error.message : std::string()));

  result = verifier.Repair();
  CHECK(result == eRepairNotPossible, "repairing returned " << result);

  CHECK(verifier.GetLastError(&error) && error.code == ecNotRepairableInPlace, "the error is not ecNotRepairableInPlace");
  CHECK(error.message.find(name) != std::string::npos, "the name is missing: " << error.message);
  CHECK(error.message.find(reason) != std::string::npos, "the reason is missing: " << error.message);
  CHECK(EndsWith(error.filename, name), "the error names " << error.filename);
  CHECK(storage.writes == 0 && storage.creates == 0, "the refused repair wrote or created a file");
  CHECK(storage.Content(name) == content, "the refused file changed");

  return 0;
}

// What in-place repair refuses fails the repair of a stored file untouched
int test13(const u32 threads)
{
  TestSet set("storage_test13", {3 * BLOCKSIZE, 3 * BLOCKSIZE}, 4);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  {
    auto storage = NewStorage();
    set.Store(*storage);
    const std::string longer = set.contents[0] + "xyz";
    storage->Put(set.names[0], longer);

    auto verifier = NewVerifier(storage, threads);
    CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");
    if (RefusedInPlace(*verifier, *storage, set.names[0], "its size differs", longer))
      return 1;
  }

  {
    auto storage = NewStorage();
    storage->Put(set.names[0], set.contents[1]);
    storage->HoldMissing(set.names[1]);

    auto verifier = NewVerifier(storage, threads);
    CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");
    if (RefusedInPlace(*verifier, *storage, set.names[0], "needed to repair", set.contents[1]))
      return 1;
    CHECK(!Exists(set.names[1]), "the refused repair wrote to disk");
  }

  TestSet forged("storage_test13f", {5 * BLOCKSIZE}, 0);
  CHECK(forged.created == eSuccess, "creating the set returned " << forged.created);
  ForgeHashFull(forged.Par2File());

  {
    auto storage = NewStorage();
    forged.Store(*storage);

    auto verifier = NewVerifier(storage, threads);
    verifier->SetFullHash(true);
    CHECK(verifier->AddPar2File(forged.Par2File()) == eSuccess, "reading the forged set failed");
    if (RefusedInPlace(*verifier, *storage, forged.names[0], "does not match", forged.contents[0]))
      return 1;
  }

  return 0;
}

// The recovery files a TestSet made
std::vector<std::string> VolumeFiles(const TestSet &set)
{
  std::vector<std::string> volumes;
  for (int first = 0; first < 64; ++first)
    for (int count = 1; count <= 64; ++count)
    {
      const std::string name = set.prefix + ".vol" + std::to_string(first) + "+" + std::to_string(count) + ".par2";
      if (Exists(name))
        volumes.push_back(name);
    }
  return volumes;
}

// A repair short of recovery blocks leaves stored files alone, and succeeds
// once more are added
int test14(const u32 threads)
{
  TestSet set("storage_test14", {4 * BLOCKSIZE, 2 * BLOCKSIZE}, 4);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  auto storage = NewStorage();
  storage->Put(set.names[0], set.contents[0]);
  Damage(*storage, set.names[0], 3 * BLOCKSIZE + 1);
  storage->HoldMissing(set.names[1]);
  const std::string damaged = storage->Content(set.names[0]);

  const std::vector<std::string> volumes = VolumeFiles(set);
  CHECK(!volumes.empty(), "the set has no recovery files");
  for (const auto &volume : volumes)
    std::rename(volume.c_str(), (volume + ".away").c_str());

  auto verifier = NewVerifier(storage, threads);
  CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

  Result result = verifier->Verify();
  for (const auto &volume : volumes)
    std::rename((volume + ".away").c_str(), volume.c_str());
  CHECK(result == eRepairNotPossible, "verifying without recovery blocks returned " << result);
  result = verifier->Repair();
  CHECK(result == eRepairNotPossible, "repairing without recovery blocks returned " << result);
  CHECK(storage->writes == 0 && storage->creates == 0, "the failed repair wrote or created a file");
  CHECK(storage->Content(set.names[0]) == damaged, "the failed repair changed the damaged file");

  for (const auto &volume : volumes)
    CHECK(verifier->AddPar2File(volume) == eSuccess, "reading " << volume << " failed");

  result = verifier->Verify();
  CHECK(result == eRepairPossible, "verifying with recovery blocks returned " << result);
  result = verifier->Repair();
  CHECK(result == eSuccess, "repairing with recovery blocks returned " << result);
  CHECK(storage->Content(set.names[0]) == set.contents[0], "the damaged file was not repaired");
  CHECK(storage->Content(set.names[1]) == set.contents[1], "the missing file was not rebuilt");

  return 0;
}

// Cancels a repair once it starts rebuilding blocks
class CancelOnProcessing : public Par2Observer
{
public:
  void OnProgress(Phase phase, u32 permille) override
  {
    if (phase == phProcessing && verifier)
      verifier->Cancel();
  }

  Par2Verifier *verifier = 0;
};

// A cancelled repair keeps the stored files it wrote and created
int test15(const u32 threads)
{
  TestSet set("storage_test15", {8 * BLOCKSIZE, 6 * BLOCKSIZE}, 9);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  auto storage = NewStorage();
  storage->Put(set.names[0], set.contents[0]);
  Damage(*storage, set.names[0], 2 * BLOCKSIZE);
  Damage(*storage, set.names[0], 5 * BLOCKSIZE);
  storage->HoldMissing(set.names[1]);

  CancelOnProcessing canceller;
  auto verifier = NewVerifier(storage, threads);
  verifier->SetMemoryLimit(1);
  verifier->SetObserver(&canceller);
  CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");
  for (const auto &volume : VolumeFiles(set))
    CHECK(verifier->AddPar2File(volume) == eSuccess, "reading " << volume << " failed");

  Result result = verifier->Verify();
  CHECK(result == eRepairPossible, "verifying returned " << result);

  canceller.verifier = verifier.get();
  result = verifier->Repair();
  canceller.verifier = 0;
  CHECK(result == eCancelled, "the cancelled repair returned " << result);
  CHECK(storage->creates == 1, "Create was asked " << storage->creates << " times");
  {
    std::lock_guard<std::mutex> lock(storage->mutex);
    CHECK(storage->files.count(set.names[0]) == 1 && storage->files.count(set.names[1]) == 1, "a stored file went away");
  }
  CHECK(storage->Content(set.names[1]).size() == set.contents[1].size(), "the created file changed size");

  Par2Error error;
  CHECK(!verifier->GetLastError(&error) || error.code != ecInternalError, "the cancelled repair tried to delete or rename a stored file");

  verifier->ClearCancel();
  result = verifier->Verify();
  CHECK(result == eRepairPossible || result == eSuccess, "verifying after the cancel returned " << result);
  if (result == eRepairPossible)
  {
    result = verifier->Repair();
    CHECK(result == eSuccess, "repairing after the cancel returned " << result);
  }
  CHECK(storage->Content(set.names[0]) == set.contents[0], "the damaged file was not repaired");
  CHECK(storage->Content(set.names[1]) == set.contents[1], "the missing file was not rebuilt");
  CHECK(storage->creates == 1, "the second repair created the file again");

  return 0;
}

// Reading back what a repair wrote catches a storage which corrupts it
int test16(const u32 threads)
{
  TestSet set("storage_test16", {4 * BLOCKSIZE, 2 * BLOCKSIZE}, 4);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  for (int missing = 0; missing < 2; ++missing)
  {
    auto storage = NewStorage();
    set.Store(*storage);
    if (missing)
      storage->HoldMissing(set.names[1]);
    else
      Damage(*storage, set.names[1], BLOCKSIZE + 1);

    auto verifier = NewVerifier(storage, threads);
    CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

    Result result = verifier->Verify();
    CHECK(result == eRepairPossible, "verifying returned " << result);

    storage->corrupting = true;
    result = verifier->Repair();
    CHECK(result == eRepairFailed, "repairing through a corrupting storage returned " << result);
    CHECK(storage->ReadsOf(set.names[1]) > 0, "nothing was read back");
  }

  return 0;
}

// Failing Create and Write give the file-error codes with the reason and name
int test17(const u32 threads)
{
  TestSet set("storage_test17", {4 * BLOCKSIZE, 2 * BLOCKSIZE}, 4);
  CHECK(set.created == eSuccess, "creating the set returned " << set.created);

  for (int failing = 0; failing < 2; ++failing)
  {
    auto storage = NewStorage();
    set.Store(*storage);
    if (failing == 0)
    {
      storage->HoldMissing(set.names[1]);
      storage->createfailure = "the volume is full";
    }
    else
    {
      Damage(*storage, set.names[1], BLOCKSIZE + 1);
      storage->writefailure = "the volume is read-only";
    }

    auto verifier = NewVerifier(storage, threads);
    CHECK(verifier->AddPar2File(set.Par2File()) == eSuccess, "reading the set failed");

    Result result = verifier->Verify();
    CHECK(result == eRepairPossible, "verifying returned " << result);

    result = verifier->Repair();
    CHECK(result == eFileIOError, "repairing with failure " << failing << " returned " << result);

    Par2Error error;
    CHECK(verifier->GetLastError(&error), "no error was recorded");
    CHECK(error.code == (failing == 0 ? ecFileCreateFailed : ecFileWriteFailed), "the error code is " << error.code);
    CHECK(error.message.find(failing == 0 ? "the volume is full" : "the volume is read-only") != std::string::npos,
          "the reason is missing: " << error.message);
    CHECK(error.message.find(set.names[1]) != std::string::npos, "the name is missing: " << error.message);
    CHECK(storage->Content(set.names[0]) == set.contents[0], "the intact file changed");
  }

  return 0;
}

} // namespace

int main()
{
  typedef int (*Test)(u32);
  const std::pair<const char *, Test> tests[] = {
    {"test1", test1},
    {"test2", test2},
    {"test3", test3},
    {"test4", test4},
    {"test5", test5},
    {"test6", test6},
    {"test7", test7},
    {"test8", test8},
    {"test9", test9},
    {"test10", test10},
    {"test11", test11},
    {"test12", test12},
    {"test13", test13},
    {"test14", test14},
    {"test15", test15},
    {"test16", test16},
    {"test17", test17},
  };

  for (const u32 threads : {1u, 2u, 0u})
  {
    for (const auto &test : tests)
    {
      if (test.second(threads))
      {
        std::cerr << "FAILED: " << test.first << " at " << threads << " threads" << std::endl;
        return 1;
      }
    }
  }

  std::cout << "SUCCESS: storage_test complete." << std::endl;

  return 0;
}
