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
#include <cstddef>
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

#include "libpar2internal.h"

#include <par2/libpar2.h>
#include <par2/storage.h>

using namespace par2;

namespace
{

const size_t BLOCKSIZE = 4096;

typedef std::set<u64> Blocks;

// One file a MemoryStorage holds
struct Entry
{
  bool exists = false;
  std::string data;
  u32 holds = 0;
  u32 opens = 0;
  u32 creates = 0;
  std::atomic<u32> reads{0};
  std::mutex mutex;
  Blocks written;         // The blocks written in
};

// Holds the files put in it, in memory, and notes what it is asked. The
// operation named by failing gives reason, or throws when there is none.
class MemoryStorage : public Storage
{
public:
  bool Holds(const std::string &name) override
  {
    std::string reason;
    Fails("Holds", reason);
    auto entry = files.find(name);
    if (entry == files.end())
      return false;
    ++entry->second.holds;
    return true;
  }

  std::unique_ptr<StorageFile> Open(const std::string &name, std::string &reason) override;
  std::unique_ptr<StorageFile> Create(const std::string &name, u64 size, std::string &reason) override;

  bool Fails(const std::string &operation, std::string &reason) const
  {
    if (operation != failing)
      return false;
    if (failure.empty())
      throw std::runtime_error("the storage threw");
    reason = failure;
    return true;
  }

  std::map<std::string, Entry> files;
  std::string failing;
  std::string failure;
  bool corrupting = false;       // Whether Write changes a byte of what it is given
  Par2Verifier *cancelling = 0;  // What Write cancels
};

class MemoryFile : public StorageFile
{
public:
  MemoryFile(const MemoryStorage &storage, Entry &entry) : storage(storage), entry(entry) {}

  u64 Size() const override {return entry.data.size();}

  bool Read(u64 offset, void *buffer, size_t length, std::string &reason) override
  {
    ++entry.reads;
    if (storage.Fails("Read", reason))
      return false;
    memcpy(buffer, &entry.data.at((size_t)(offset + length - 1)) - (length - 1), length);
    return true;
  }

  bool Write(u64 offset, const void *buffer, size_t length, std::string &reason) override
  {
    if (storage.Fails("Write", reason))
      return false;
    memcpy(&entry.data.at((size_t)(offset + length - 1)) - (length - 1), buffer, length);
    if (storage.corrupting)
      entry.data[(size_t)offset] ^= 1;

    if (storage.cancelling)
      storage.cancelling->Cancel();

    std::lock_guard<std::mutex> lock(entry.mutex);
    for (u64 block = offset / BLOCKSIZE; block * BLOCKSIZE < offset + length; ++block)
      entry.written.insert(block);
    return true;
  }

private:
  const MemoryStorage &storage;
  Entry &entry;
};

std::unique_ptr<StorageFile> MemoryStorage::Open(const std::string &name, std::string &reason)
{
  Entry &entry = files.at(name);
  ++entry.opens;
  if (Fails("Open", reason) || !entry.exists)
    return nullptr;
  return std::unique_ptr<StorageFile>(new MemoryFile(*this, entry));
}

std::unique_ptr<StorageFile> MemoryStorage::Create(const std::string &name, u64 size, std::string &reason)
{
  Entry &entry = files.at(name);
  ++entry.creates;
  if (Fails("Create", reason))
    return nullptr;
  entry.exists = true;
  entry.data.assign((size_t)size, '\0');
  return std::unique_ptr<StorageFile>(new MemoryFile(*this, entry));
}

void WriteFile(const std::string &name, const std::string &content)
{
  std::ofstream file(name.c_str(), std::ofstream::out | std::ofstream::binary);
  file << content;
}

// Empty when there is no such file
std::string ReadFile(const std::string &name)
{
  std::ifstream file(name.c_str(), std::ifstream::in | std::ifstream::binary);
  return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

// The packets of a PAR2 file
std::vector<std::string> ReadPackets(const std::string &name)
{
  const std::string content = ReadFile(name);
  std::vector<std::string> packets;
  for (size_t offset = 0; offset < content.size(); offset += packets.back().size())
  {
    PACKET_HEADER header;
    memcpy(&header, &content.at(offset), sizeof(header));
    packets.push_back(content.substr(offset, (size_t)(u64)header.length));
  }
  return packets;
}

bool IsPacket(const std::string &packet, const PACKETTYPE &type)
{
  return 0 == memcmp(&packet[offsetof(PACKET_HEADER, type)], &type, sizeof(type));
}

// Give a packet which was changed the length and hash it should have
void Reseal(std::string &packet)
{
  leu64 length;
  length = packet.size();
  memcpy(&packet[offsetof(PACKET_HEADER, length)], &length, sizeof(length));

  const size_t start = offsetof(PACKET_HEADER, setid);
  MD5Context context;
  context.Update(&packet[start], packet.size() - start);
  MD5Hash hash;
  context.Final(hash);
  memcpy(&packet[offsetof(PACKET_HEADER, hash)], &hash, sizeof(hash));
}

bool EndsWith(const std::string &text, const std::string &end)
{
  return text.size() >= end.size() && 0 == text.compare(text.size() - end.size(), end.size(), end);
}

// A set of data files, held in storage and not on disk, and a verifier for it
class TestSet
{
public:
  TestSet(const std::vector<size_t> &sizes, const u32 recovery, const u32 threads)
    : par2file("storage.par2"), extra("storage_extra.data"), storage(std::make_shared<MemoryStorage>())
  {
    par2files = {par2file, "storage.vol0+" + std::to_string(recovery) + ".par2"};
    disk = {par2files[0], par2files[1], extra};
    for (size_t i = 0; i < sizes.size(); ++i)
    {
      names.push_back("storage_" + std::to_string(i) + ".data");
      disk.push_back(names[i]);
      disk.push_back(names[i] + ".1");

      std::string content;
      for (size_t j = 0; j < sizes[i]; ++j)
        content.push_back((char)(j * (32 + i) + j / 256 + j / 4099 + i * 7));
      contents.push_back(content);
    }
    Clean();

    for (size_t i = 0; i < names.size(); ++i)
      WriteFile(names[i], contents[i]);

    Par2Creator creator("");
    creator.SetSourceFiles(names);
    creator.SetBlockSize(BLOCKSIZE);
    creator.SetRecoveryBlockCount(recovery);
    creator.SetRecoveryFileScheme(scUniform, 1);
    if (eSuccess != creator.Create("storage"))
      throw std::runtime_error("the set could not be created");

    for (size_t i = 0; i < names.size(); ++i)
    {
      std::remove(names[i].c_str());
      Put(i, contents[i]);
    }

    Backends backends;
    backends.storage = storage;
    verifier.reset(new Par2Verifier("", backends));
    verifier->SetThreadCounts(threads, threads);
  }

  ~TestSet() {Clean();}

  Entry &Stored(size_t i) {return storage->files[names[i]];}

  void Put(size_t i, const std::string &content)
  {
    Stored(i).exists = true;
    Stored(i).data = content;
  }

  void Lose(size_t i) {Stored(i).exists = false;}
  void Damage(size_t i, size_t offset) {Stored(i).data[offset] ^= 0x5a;}
  bool Whole(size_t i) {return Stored(i).exists && Stored(i).data == contents[i];}

  // Have the set record a wrong hash for the whole of a file
  void MisstateHash(size_t i) const
  {
    for (const auto &par2 : par2files)
    {
      std::string content;
      for (std::string packet : ReadPackets(par2))
      {
        if (IsPacket(packet, filedescriptionpacket_type) && std::string::npos != packet.find(names[i]))
        {
          packet[offsetof(FILEDESCRIPTIONPACKET, hashfull)] ^= 1;
          Reseal(packet);
        }
        content += packet;
      }
      WriteFile(par2, content);
    }
  }

  // Have the set record another name for a file, which storage then holds it
  // under, beside the one that describes it
  void Rename(size_t i, const std::string &name)
  {
    std::string content = ReadFile(par2file);
    for (std::string packet : ReadPackets(par2file))
    {
      if (!IsPacket(packet, filedescriptionpacket_type) || std::string::npos == packet.find(names[i]))
        continue;

      memcpy(&packet[offsetof(PACKET_HEADER, type)], &unicodefilenamepacket_type, sizeof(PACKETTYPE));
      packet.resize(sizeof(UNICODEFILENAMEPACKET));
      for (const char character : name)
        packet += {character, '\0'};
      packet.resize((packet.size() + 3) / 4 * 4);
      Reseal(packet);
      content += packet;
    }
    WriteFile(par2file, content);

    storage->files.erase(names[i]);
    names[i] = name;
    Put(i, contents[i]);
  }

  bool Untouched(void) const
  {
    for (const auto &file : storage->files)
      if (file.second.creates != 0 || !file.second.written.empty())
        return false;
    return true;
  }

  // Whether the last call failed with that code, naming that file
  bool Failed(ErrorCode code, size_t i, const std::string &reason) const
  {
    Par2Error error;
    return verifier->GetLastError(&error) && error.code == code && EndsWith(error.filename, names[i])
           && error.message.find(reason) != std::string::npos;
  }

  Par2VerifyResult Numbers(void) const
  {
    Par2VerifyResult numbers;
    verifier->GetVerifyResult(&numbers);
    return numbers;
  }

  const std::string par2file;
  std::vector<std::string> par2files;
  const std::string extra;    // Somewhere to put an extra file
  std::vector<std::string> names;
  std::vector<std::string> contents;
  std::shared_ptr<MemoryStorage> storage;
  std::unique_ptr<Par2Verifier> verifier;

private:
  void Clean(void) const
  {
    for (const auto &name : disk)
      std::remove(name.c_str());
  }

  std::vector<std::string> disk;
};

#define CHECK(condition)                                                \
  do {                                                                  \
    if (!(condition)) {                                                 \
      std::cerr << "line " << __LINE__ << ": " << #condition << std::endl; \
      return 1;                                                         \
    }                                                                   \
  } while (0)

#define CHECK_RESULT(call, expected)                                    \
  do {                                                                  \
    const Result result = (call);                                       \
    if (result != (expected)) {                                         \
      std::cerr << "line " << __LINE__ << ": " << #call << " returned " << result << std::endl; \
      return 1;                                                         \
    }                                                                   \
  } while (0)

// The files the observer was told of during a scan, and what went wrong
class Reports : public Par2Observer
{
public:
  void OnFileDone(Phase phase, const Par2FileResult &result) override
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (phase == phScanning)
      files.push_back(result);
  }

  void OnError(const Par2Error &) override {++errors;}
  void OnWarning(const Par2Warning &warning) override
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (warning.code == wcInPlaceIncomplete)
      incomplete.push_back(warning.message);
  }

  std::mutex mutex;
  std::vector<Par2FileResult> files;
  std::atomic<u32> errors{0};
  std::vector<std::string> incomplete;  // What was said of files left partly repaired
};

// Whole files verify through storage, and unread when their blocks are known
int test1(const u32 threads)
{
  TestSet set({5 * BLOCKSIZE + 100, 3 * BLOCKSIZE}, 2, threads);
  CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
  CHECK(set.verifier->SetKnownBlocks(set.names[0], std::vector<KnownBlock>(6, kbPresent)));

  Reports reports;
  set.verifier->SetObserver(&reports);
  CHECK_RESULT(set.verifier->Verify(), eSuccess);
  CHECK(set.Stored(0).reads == 0 && set.Stored(1).reads > 0);

  CHECK(reports.files.size() == 2);
  for (const auto &file : reports.files)
    CHECK(file.target && file.complete && EndsWith(file.localfilename, file.filename));
  for (size_t i = 0; i < 2; ++i)
    CHECK(set.Stored(i).holds == 1 && set.Stored(i).opens == 1);

  const u32 reads = set.Stored(1).reads;
  CHECK(set.verifier->SetKnownBlocks(set.names[1], std::vector<KnownBlock>(3, kbPresent)));
  CHECK_RESULT(set.verifier->Verify(), eSuccess);
  CHECK(set.Stored(0).reads == 0 && set.Stored(1).reads == reads);

  return 0;
}

// A stored file is found only by its own name in the storage, though a copy of
// it on disk supplies its blocks
int test2(const u32 threads)
{
  TestSet set({6 * BLOCKSIZE, 3 * BLOCKSIZE}, 1, threads);
  set.Damage(0, 2 * BLOCKSIZE + 17);
  set.Lose(1);
  WriteFile(set.names[1], set.contents[1]);

  CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
  CHECK_RESULT(set.verifier->Verify({"./" + set.names[1]}), eRepairNotPossible);
  CHECK(set.Numbers().damagedfilecount == 1 && set.Numbers().missingfilecount == 1);
  CHECK(set.Numbers().availableblockcount == 5);

  std::vector<bool> found;
  CHECK(set.verifier->GetFoundBlocks(set.names[0], &found));
  CHECK(found == std::vector<bool>({true, true, false, true, true, true}));

  WriteFile(set.extra, set.contents[1]);
  CHECK_RESULT(set.verifier->Verify({set.extra}), eRepairPossible);
  CHECK(set.Numbers().renamedfilecount == 0 && set.Numbers().missingfilecount == 1);
  CHECK(set.Numbers().availableblockcount == 8);

  std::remove(set.names[1].c_str());
  CHECK_RESULT(set.verifier->Repair(), eSuccess);
  CHECK(set.Whole(0) && set.Whole(1));
  CHECK(ReadFile(set.extra) == set.contents[1] && ReadFile(set.names[1]).empty());

  return 0;
}

// Files fed one at a time are scanned through storage, and one which was not
// fed is not written over
int test3(const u32 threads)
{
  TestSet set({4 * BLOCKSIZE, 2 * BLOCKSIZE}, 2, threads);
  CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);

  CHECK_RESULT(set.verifier->VerifyFile(set.names[0]), eRepairPossible);
  CHECK_RESULT(set.verifier->Repair(), eFileIOError);
  CHECK(set.Failed(ecNotVerified, 1, "not scanned") && set.Untouched());

  CHECK_RESULT(set.verifier->VerifyFile(set.names[0]), eRepairPossible);
  CHECK_RESULT(set.verifier->VerifyFile(set.names[1]), eSuccess);

  return 0;
}

// Data skipping and rename-only matching are refused before anything is read
int test4(const u32 threads)
{
  for (const bool skipping : {true, false})
  {
    TestSet set({4 * BLOCKSIZE}, 1, threads);
    set.verifier->SetDataSkipping(skipping);
    set.verifier->SetRenameOnly(!skipping);
    CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);

    CHECK_RESULT(set.verifier->Verify(), eInvalidCommandLineArguments);
    CHECK(set.Failed(ecStorageUnsupported, 0, skipping ? "Data skipping" : "Rename-only"));
    if (skipping)
      CHECK_RESULT(set.verifier->VerifyFile(set.names[0]), eInvalidCommandLineArguments);
    CHECK(set.Stored(0).opens == 0);
  }

  return 0;
}

// What the storage fails to do is reported with its reason and the file's name
int test5(const u32 threads)
{
  const std::string reason = "the storage is offline";
  const struct
  {
    bool repair;            // Whether it starts failing after the verify
    bool missing;           // Whether the file is missing rather than damaged
    const char *operation;
    std::string failure;    // Empty to throw
    Result result;
    ErrorCode code;
  } cases[] = {
    {false, false, "Holds",  "",     eLogicError,     ecInternalError},
    {false, false, "Open",   reason, eRepairPossible, ecFileOpenFailed},
    {false, false, "Read",   reason, eFileIOError,    ecFileReadFailed},
    {false, false, "Read",   "",     eLogicError,     ecInternalError},
    {true,  true,  "Open",   reason, eFileIOError,    ecFileOpenFailed},
    {true,  true,  "Create", reason, eFileIOError,    ecFileCreateFailed},
    {true,  false, "Write",  reason, eFileIOError,    ecFileWriteFailed},
    {true,  true,  "Write",  "",     eLogicError,     ecInternalError},
  };

  for (const auto &c : cases)
  {
    TestSet set({4 * BLOCKSIZE}, 4, threads);
    if (c.missing)
      set.Lose(0);
    else
      set.Damage(0, 0);

    CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
    if (c.repair)
      CHECK_RESULT(set.verifier->Verify(), eRepairPossible);

    set.storage->failing = c.operation;
    set.storage->failure = c.failure;
    CHECK_RESULT(c.repair ? set.verifier->Repair() : set.verifier->Verify(), c.result);

    Par2Error error;
    CHECK(set.verifier->GetLastError(&error) && error.code == c.code);
    CHECK(c.failure.empty() || (set.Failed(c.code, 0, reason) && set.Failed(c.code, 0, set.names[0])));
  }

  return 0;
}

// A stored file is repaired in place whether in-place repair is on or off, and
// a disk file only when it is on, and neither before there are recovery blocks
int test6(const u32 threads)
{
  for (const bool inplace : {false, true})
  {
    TestSet set({4 * BLOCKSIZE + 300, 3 * BLOCKSIZE, BLOCKSIZE}, 2, threads);
    set.Damage(0, 2 * BLOCKSIZE);
    std::string damaged = set.contents[1];
    damaged[5] ^= 1;
    WriteFile(set.names[1], damaged);
    set.storage->files.erase(set.names[1]);

    set.verifier->SetInPlaceRepair(inplace);
    CHECK_RESULT(set.verifier->AddPar2File(set.par2file, false), eSuccess);
    CHECK_RESULT(set.verifier->Verify(), eRepairNotPossible);
    CHECK_RESULT(set.verifier->Repair(), eRepairNotPossible);
    CHECK(set.Untouched());

    CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
    CHECK_RESULT(set.verifier->Repair(), eSuccess);
    CHECK(set.Whole(0) && set.Stored(0).written == Blocks({2}));
    CHECK(set.Whole(2) && set.Stored(2).written.empty());
    CHECK(ReadFile(set.names[1]) == set.contents[1] && ReadFile(set.names[1] + ".1") == (inplace ? "" : damaged));
    CHECK(set.verifier->GetBackupFiles().size() == (inplace ? 0 : 1) && set.verifier->GetRenamedFiles().empty());
  }

  return 0;
}

// A missing file is created and written whole, and one known to hold none of
// its blocks is written whole without being read
int test7(const u32 threads)
{
  TestSet set({3 * BLOCKSIZE + 7, 2 * BLOCKSIZE}, 6, threads);
  set.Lose(0);
  set.Put(1, std::string(2 * BLOCKSIZE, '\0'));

  CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
  CHECK(set.verifier->SetKnownBlocks(set.names[1], std::vector<KnownBlock>(2, kbMissing)));
  CHECK_RESULT(set.verifier->Verify(), eRepairPossible);
  CHECK_RESULT(set.verifier->Repair(false), eSuccess);
  CHECK(set.Whole(0) && set.Stored(0).creates == 1);
  CHECK(set.Whole(1) && set.Stored(1).creates == 0 && set.Stored(1).reads == 0);

  return 0;
}

// What cannot be repaired in place fails the repair before anything is written
int test8(const u32 threads)
{
  enum Problem {LONGER, OTHERS, SHIFTED, MISHASHED};
  const struct
  {
    Problem problem;
    const char *reason;
  } cases[] = {
    {LONGER,    "size differs"},
    {OTHERS,    "needed to repair"},   // It holds a file which is missing on disk
    {SHIFTED,   "needed to repair"},   // It holds its own blocks out of place
    {MISHASHED, "as a whole does not match"},
  };

  for (const auto &c : cases)
  {
    TestSet set({5 * BLOCKSIZE, 5 * BLOCKSIZE}, 6, threads);
    if (c.problem == LONGER)
      set.Put(1, set.contents[1] + "xyz");
    else if (c.problem == OTHERS)
      set.Put(1, set.contents[0]);
    else if (c.problem == SHIFTED)
      set.Put(1, set.contents[1].substr(100) + std::string(100, 'z'));
    else
      set.MisstateHash(1);

    if (c.problem == OTHERS)
      set.storage->files.erase(set.names[0]);
    else
      set.Damage(0, 0);

    set.verifier->SetFullHash(true);
    CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
    CHECK_RESULT(set.verifier->Verify(), eRepairPossible);
    CHECK(set.Numbers().renamedfilecount == 0 && set.verifier->GetRenamedFiles().empty());
    CHECK_RESULT(set.verifier->Repair(), eRepairNotPossible);
    CHECK(set.Failed(ecNotRepairableInPlace, 1, c.reason) && set.Untouched());
  }

  return 0;
}

// A cancelled repair keeps the files it wrote to and created, and can be run
// again
int test9(const u32 threads)
{
  TestSet set({8 * BLOCKSIZE, 6 * BLOCKSIZE}, 8, threads);
  set.Rename(1, "storage/1.data");
  set.Damage(0, 0);
  set.Lose(1);
  WriteFile(set.extra, set.contents[1]);

  Reports reports;
  set.verifier->SetObserver(&reports);
  set.storage->cancelling = set.verifier.get();
  CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
  CHECK_RESULT(set.verifier->Verify({set.extra}), eRepairPossible);
  CHECK_RESULT(set.verifier->Repair(), eCancelled);
  CHECK(!set.Stored(1).written.empty() && !set.Whole(0) && !set.Whole(1));
  CHECK(reports.errors == 0 && reports.incomplete.size() == 2);
  CHECK(std::string::npos != (reports.incomplete[0] + reports.incomplete[1]).find("\"" + set.names[1] + "\""));

  set.storage->cancelling = 0;
  set.verifier->ClearCancel();
  CHECK_RESULT(set.verifier->Verify(), eRepairPossible);
  CHECK_RESULT(set.verifier->Repair(), eSuccess);
  CHECK(set.Whole(0) && set.Whole(1) && set.Stored(1).creates == 1);

  return 0;
}

// Reading back what a repair wrote catches a storage which corrupts it
int test10(const u32 threads)
{
  for (const bool missing : {true, false})
  {
    TestSet set({2 * BLOCKSIZE}, 2, threads);
    if (missing)
      set.Lose(0);
    else
      set.Damage(0, 0);

    set.storage->corrupting = true;
    CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
    CHECK_RESULT(set.verifier->Verify(), eRepairPossible);
    CHECK_RESULT(set.verifier->Repair(), eRepairFailed);
  }

  return 0;
}

// Damaged ranges apply to a stored file with in-place repair off
int test11(const u32 threads)
{
  TestSet set({4 * BLOCKSIZE}, 1, threads);
  set.Damage(0, 10);
  set.Damage(0, BLOCKSIZE + 2000);

  CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
  CHECK(set.verifier->SetDamagedRanges(set.names[0], {Par2ByteRange{10, 1}, Par2ByteRange{BLOCKSIZE + 2000, 1}}));
  CHECK_RESULT(set.verifier->Verify(), eRepairPossible);
  CHECK(set.Numbers().recoveryblocksneeded == 1);
  CHECK_RESULT(set.verifier->Repair(), eSuccess);
  CHECK(set.Whole(0));

  return 0;
}

// A stored file whose block hashes were lost is rebuilt whole, and a copy on
// disk, which can only be matched as a whole, is not renamed into its place
int test12(const u32 threads)
{
  for (const bool missing : {true, false})
  {
    TestSet set({5 * BLOCKSIZE}, 5, threads);
    for (const std::string &name : set.par2files)
    {
      std::string content;
      for (const std::string &packet : ReadPackets(name))
        if (!IsPacket(packet, fileverificationpacket_type))
          content += packet;
      WriteFile(name, content);
    }
    if (missing)
      set.Lose(0);
    else
      set.Damage(0, 0);
    WriteFile(set.extra, set.contents[0]);

    CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
    CHECK_RESULT(set.verifier->Verify({set.extra}), eRepairPossible);
    CHECK_RESULT(set.verifier->Repair(), eSuccess);
    CHECK(set.Whole(0) && ReadFile(set.extra) == set.contents[0]);
  }

  return 0;
}

// A missing stored file is not looked for on disk under another name the set
// records for it
int test13(const u32 threads)
{
  TestSet set({3 * BLOCKSIZE}, 3, threads);
  const std::string described = set.names[0];
  set.Rename(0, "storage_unicode.data");
  set.Lose(0);
  WriteFile(described, set.contents[0]);

  CHECK_RESULT(set.verifier->AddPar2File(set.par2file), eSuccess);
  CHECK_RESULT(set.verifier->Verify(), eRepairPossible);
  CHECK(set.Numbers().missingfilecount == 1 && set.Numbers().availableblockcount == 0);
  CHECK_RESULT(set.verifier->Repair(), eSuccess);
  CHECK(set.Whole(0) && ReadFile(described) == set.contents[0]);

  return 0;
}

} // namespace

int main()
{
  int (*const tests[])(u32) = {test1, test2, test3, test4, test5, test6, test7, test8, test9, test10, test11, test12, test13};

  for (const u32 threads : {1u, 2u, 0u})
  {
    int number = 0;
    for (const auto test : tests)
    {
      ++number;
      if (test(threads))
      {
        std::cerr << "FAILED: test" << number << " at " << threads << " threads" << std::endl;
        return 1;
      }
    }
  }

  std::cout << "SUCCESS: storage_test complete." << std::endl;

  return 0;
}
