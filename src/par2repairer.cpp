//  This file is part of par2cmdline (a PAR 2.0 compatible file verification and
//  repair tool). See http://parchive.sourceforge.net for details of PAR 2.0.
//
//  Copyright (c) 2003 Peter Brian Clements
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
#include "filechecksummer_slide.h"

#include <functional>

namespace par2
{

#ifdef _MSC_VER
#ifdef _DEBUG
#undef THIS_FILE
static char THIS_FILE[]=__FILE__;
#define new DEBUG_NEW
#endif
#endif

// Test whether filename has a .par2 / .PAR2 / .Par2 extension.
bool Par2Repairer::IsPar2Filename(const std::string &filename)
{
  if (filename.size() < 5)
    return false;

  // Check that filename ends with ".par2" (case-insensitive).
  const char *ext = filename.c_str() + filename.size() - 5;
  if (ext[0] != '.')
    return false;

  return (tolower(static_cast<unsigned char>(ext[1])) == 'p'
    && tolower(static_cast<unsigned char>(ext[2])) == 'a'
    && tolower(static_cast<unsigned char>(ext[3])) == 'r'
    && ext[4] == '2');
}

Par2Repairer::Par2Repairer(const Backends &backends)
: backends(backends)
, observer(0)
, verbosity(vbNone)
, cancelled(false)
, packetsloaded(0)
, searchpath()
, basepath()
, totalthreads(default_threads())
, filethreads(_FILE_THREADS)
, scanmemorylimit(0)
, blockpool()
, activereaders(0)
, setid()
, totaldatasize(0)
, recoverypacketmap()
, diskFileMap()
, packetfiles()
, emptypar2files()
, sourcefilemap()
, sourcefiles()
, verifylist()
, backuplist()
, backupnames()
, inplacefiles()
, par2list()
, sourceblocks()
, targetblocks()
, scanningprepared(false)
, storageresolved(false)
, blockverifiable(false)
, verificationhashtable()
, unverifiablesourcefiles()
, regions()
, erasuresolutions()
, rs()
{
  fullhash = false;
  extrafilesskipped = false;
  skipdata = false;
  skipleaway = 0;
  inplacerepair = false;
  inplacewritten = false;
  anyvouched = false;

  firstpacket = true;
  mainpacket = 0;
  creatorpacket = 0;

  blocksize = 0;
  chunksize = 0;

  sourceblockcount = 0;
  availableblockcount = 0;
  missingblockcount = 0;

  memset(windowtable, 0, sizeof(windowtable));

  blocksallocated = false;

  completefilecount = 0;
  renamedfilecount = 0;
  damagedfilecount = 0;
  missingfilecount = 0;

  transferbuffer = 0;
  outputbuffer = 0;
}

Par2Repairer::~Par2Repairer(void)
{
  delete [] (u8*)transferbuffer;
  delete [] (u8*)outputbuffer;

  std::map<u32,RecoveryPacket*>::iterator rp = recoverypacketmap.begin();
  while (rp != recoverypacketmap.end())
  {
    delete (*rp).second;

    ++rp;
  }

  std::map<MD5Hash,Par2RepairerSourceFile*>::iterator sf = sourcefilemap.begin();
  while (sf != sourcefilemap.end())
  {
    Par2RepairerSourceFile *sourcefile = (*sf).second;
    delete sourcefile;

    ++sf;
  }

  delete mainpacket;
  delete creatorpacket;
}

// Apply the thread counts, leaving either at its default when it is zero
void Par2Repairer::ApplyThreadCounts(const u32 _nthreads, const u32 _filethreads)
{
  totalthreads = resolve_threads(_nthreads);

  // No more files are read at once than there are threads to hash them with,
  // and never none whatever the caller asked for
  filethreads = std::max(1u, std::min(_filethreads != 0 ? _filethreads : filethreads, totalthreads));
}

// The hash table and window table are built from the packets loaded so far and
// are not rebuilt per scan: PrepareVerificationHashTable appends to
// unverifiablesourcefiles and loads the hash table, so calling it twice would
// duplicate both.
bool Par2Repairer::PrepareForScanning(void)
{
  if (scanningprepared)
    return true;

  if (!PrepareVerificationHashTable())
    return false;

  if (!ComputeWindowTable())
    return false;

  scanningprepared = true;

  return true;
}

void Par2Repairer::ResolveStorage(const bool again)
{
  if (storageresolved && !again)
    return;

  for (auto *sourcefile : sourcefiles)
  {
    if (0 == sourcefile || 0 == sourcefile->GetDescriptionPacket())
      continue;

    sourcefile->SetStored(backends.storage && backends.storage->Holds(sourcefile->FileName()));
  }

  storageresolved = true;
}

bool Par2Repairer::RefuseForStorage(const bool renameonly)
{
  if (!skipdata && !renameonly)
    return false;

  for (auto *sourcefile : sourcefiles)
  {
    if (0 == sourcefile || !sourcefile->IsStored())
      continue;

    errorlog.Record(ecStorageUnsupported,
                    std::string(skipdata ? "Data skipping" : "Rename-only matching") + " cannot be used with a file held in storage",
                    sourcefile->TargetFileName());
    return true;
  }

  return false;
}

DiskFile *Par2Repairer::OpenSourceFile(Par2RepairerSourceFile *sourcefile, const std::string &pathname)
{
  if (0 == sourcefile || !sourcefile->IsStored())
  {
    auto *diskfile = new DiskFile(&errorlog);
    if (diskfile->Open(pathname))
      return diskfile;

    delete diskfile;
    return 0;
  }

  const std::string name = sourcefile->FileName();

  std::string reason;
  std::unique_ptr<StorageFile> file = backends.storage->Open(name, reason);
  if (!file)
  {
    if (!reason.empty())
      errorlog.Record(ecFileOpenFailed, "Could not open " + name + ": " + reason, sourcefile->TargetFileName());

    return 0;
  }

  return StoredDiskFile(sourcefile, std::move(file));
}

DiskFile *Par2Repairer::StoredDiskFile(Par2RepairerSourceFile *sourcefile, std::unique_ptr<StorageFile> file)
{
  auto *diskfile = new DiskFile(&errorlog, sourcefile->TargetFileName(), sourcefile->FileName(), std::move(file));
  diskfile->Open();

  return diskfile;
}

void Par2Repairer::DiscardScannedFile(DiskFile *diskfile)
{
  for (auto *sourcefile : sourcefiles)
  {
    if (0 == sourcefile)
      continue;

    if (sourcefile->GetTargetFile() == diskfile)
    {
      sourcefile->SetTargetFile(0);
      sourcefile->SetTargetExists(false);
    }

    if (sourcefile->GetCompleteFile() == diskfile)
    {
      sourcefile->SetCompleteFile(0);
      renamedlist.erase(sourcefile->TargetFileName());
    }

    // Only the blocks this file supplied: another file may hold the rest
    if (sourcefile->GetDescriptionPacket() != 0)
    {
      auto block = sourcefile->SourceBlocks();
      for (u32 i = 0; i < sourcefile->BlockCount(); ++i, ++block)
      {
        if (block->IsSet() && block->GetDiskFile() == diskfile)
          block->ClearLocation();
      }
    }
  }

  diskFileMap.Remove(diskfile);
  delete diskfile;
}

Result Par2Repairer::ScanFile(const std::string &filename, const std::string &basepath)
{
  ClearLastError();
  extrafilesskipped = false;

  if (0 == mainpacket)
  {
    errorlog.RecordIfNone(ecMainPacketMissing, "The PAR2 files do not describe a set");
    return eInsufficientCriticalData;
  }

  if (!PrepareForScanning())
  {
    errorlog.RecordIfNone(ecInternalError, "Could not prepare to scan files");
    return eLogicError;
  }

  ResolveStorage(false);

  if (RefuseForStorage(false))
    return eInvalidCommandLineArguments;

  const std::string pathname = DiskFile::GetCanonicalPathname(filename);

  DiskFile *previous = diskFileMap.Find(pathname);

  // Or under the name the set records, as a Verify opens it
  if (0 == previous)
  {
    auto expected = sourcefilesbytarget.find(pathname);
    if (expected != sourcefilesbytarget.end())
      previous = expected->second->GetTargetFile();
  }

  // A PAR2 file whose packets have been read is not scanned as data, and the
  // packets still hold its DiskFile
  if (previous != 0 && packetfiles.count(previous) != 0)
  {
    return ScanOutcome();
  }

  if (previous != 0)
    DiscardScannedFile(previous);

  // Which source file the set expects at this path, if any
  auto expected = sourcefilesbytarget.find(pathname);
  Par2RepairerSourceFile *sourcefile = (expected == sourcefilesbytarget.end()) ? 0 : expected->second;

  DiskFile *diskfile = OpenSourceFile(sourcefile, pathname);
  if (0 == diskfile)
    return ScanOutcome();

  if (!diskFileMap.Insert(diskfile))
  {
    diskfile->Close();
    delete diskfile;

    errorlog.RecordIfNone(ecInternalError, "Could not track the file being scanned", pathname);
    return eLogicError;
  }

  // The file at the name the set records is matched in its own right, as a
  // Verify matches it before a copy found under another name, and takes its
  // blocks back from any file scanned before it
  DiskFile *copy = 0;
  std::vector<DataBlock> heldelsewhere;
  if (0 != sourcefile)
  {
    sourcefile->SetTargetExists(true);
    sourcefile->SetTargetFile(diskfile);

    copy = sourcefile->GetCompleteFile();
    sourcefile->SetCompleteFile(0);

    if (blocksallocated && sourcefile->GetDescriptionPacket() != 0)
    {
      auto block = sourcefile->SourceBlocks();
      for (u32 i = 0; i < sourcefile->BlockCount(); ++i, ++block)
      {
        heldelsewhere.push_back(*block);
        block->ClearLocation();
      }
    }
  }

  ProgressMeter<u64> progress(diskfile->FileSize(), phScanning, observer);

  ResetScanBuffers(1, diskfile->FileSize());

  VerifyDataFile(diskfile, sourcefile, basepath, progress);

  diskfile->Close();

  // Nothing is scanned again until the next file arrives, so the buffers are
  // given up rather than held against the memory a repair needs
  scanbuffers.Reset(0, 0);

  // A cancelled scan is discarded, leaving the file as if it had not been scanned
  const bool cancelled = IsCancelled();
  if (cancelled)
    DiscardScannedFile(diskfile);

  // What the file did not take for itself stays with the files which held it
  if (0 != sourcefile)
  {
    if (0 == sourcefile->GetCompleteFile())
      sourcefile->SetCompleteFile(copy);

    auto block = sourcefile->SourceBlocks();
    for (size_t i = 0; i < heldelsewhere.size(); ++i, ++block)
    {
      if (!block->IsSet() && heldelsewhere[i].GetDiskFile() != 0)
        block->SetLocation(heldelsewhere[i].GetDiskFile(), heldelsewhere[i].GetOffset());
    }
  }

  if (cancelled)
    return eCancelled;

  return ScanOutcome();
}

bool Par2Repairer::ExtraFilesNeeded(void) const
{
  if (recoverypacketmap.size() < RecoveryBlocksNeeded())
    return true;

  // A file missing under its own name or with nothing found may be among the
  // extra files under another name
  for (u32 filenumber = 0; filenumber < mainpacket->RecoverableFileCount(); ++filenumber)
  {
    const Par2RepairerSourceFile *sourcefile = sourcefiles[filenumber];
    if (0 == sourcefile || 0 != sourcefile->GetCompleteFile())
      continue;

    if (!sourcefile->GetTargetExists() || 0 == sourcefile->BlocksFound())
      return true;
  }

  return false;
}

Result Par2Repairer::ScanOutcome(void)
{
  UpdateVerificationResults();

  if (recoverypacketmap.size() < RecoveryBlocksNeeded())
    return eRepairNotPossible;

  if (completefilecount < mainpacket->RecoverableFileCount())
    return eRepairPossible;

  return eSuccess;
}

// Verify the source files and work out whether a repair is needed or possible
Result Par2Repairer::VerifyFiles(const std::string &basepath,
                                 std::vector<std::string> &extrafiles,
                                 const bool renameonly)
{
  ClearLastError();

  renamedlist.clear();
  othernamedfiles.clear();
  extrafilesskipped = false;

  if (!PrepareForScanning())
  {
    errorlog.RecordIfNone(ecInternalError, "Could not prepare to scan files");
    return eLogicError;
  }

  ResolveStorage(true);

  if (RefuseForStorage(renameonly))
    return eInvalidCommandLineArguments;

  ResetScanBuffers(std::max(sourcefiles.size(), extrafiles.size()));

  // Attempt to verify all of the source files
  if (!VerifySourceFiles(basepath, extrafiles) || IsCancelled())
  {
    if (IsCancelled())
      return eCancelled;

    errorlog.RecordIfNone(ecFileReadFailed, "Could not verify the source files");
    return eFileIOError;
  }

  const bool incomplete = completefilecount < mainpacket->RecoverableFileCount();

  if (incomplete && !ExtraFilesNeeded())
    extrafilesskipped = std::any_of(extrafiles.begin(), extrafiles.end(),
                                    [this](const std::string &name) {
                                      if (IsPar2Filename(name))
                                        return false;
                                      const std::string pathname = DiskFile::GetCanonicalPathname(name);
                                      return 0 == diskFileMap.Find(pathname) && DiskFile::FileExists(pathname);
                                    });
  else if (incomplete)
  {
    // Scan any extra files specified on the command line
    if (!VerifyExtraFiles(extrafiles, basepath, renameonly) || IsCancelled())
    {
      if (IsCancelled())
        return eCancelled;

      errorlog.RecordIfNone(ecInternalError, "Could not scan the extra files");
      return eLogicError;
    }
  }

  // Nothing is scanned again until the repaired files are verified, so the
  // buffers are given up rather than held against the memory a repair needs
  scanbuffers.Reset(0, 0);

  // Check the verification results
  return ScanOutcome();
}

// Rebuild whatever is missing or damaged
Result Par2Repairer::RepairFiles(const size_t memorylimit, const std::string &basepath,
                                 bool verifyafter, const bool inplacerepair)
{
  ClearLastError();

  ApplyMemoryLimit(memorylimit);

  if (!OpenInPlaceTargetFiles())
  {
    DeleteIncompleteTargetFiles();
    return eRepairNotPossible;
  }

  // Rename any damaged or missnamed target files.
  if (!RenameTargetFiles(basepath))
  {
    // Put back the files already renamed
    DeleteIncompleteTargetFiles();
    errorlog.RecordIfNone(ecFileRenameFailed, "Could not rename the damaged or misnamed files");
    return eFileIOError;
  }

  // Are we still missing any files
  if (completefilecount < mainpacket->RecoverableFileCount())
  {
    // Work out which files are being repaired, create them, and allocate
    // target DataBlocks to them, and remember them for later verification.
    if (!CreateTargetFiles())
    {
      // Delete all of the partly reconstructed files
      DeleteIncompleteTargetFiles();
      errorlog.RecordIfNone(ecFileCreateFailed, "Could not create the files to repair into");
      return eFileIOError;
    }

    // Work out which data blocks each region reads, which need to be copied
    // directly to the output, and which need to be recreated.
    PlanRegions();

    u32 outputcount = 0;
    for (const RepairRegion &region : regions)
      outputcount = std::max(outputcount, (u32)region.outputblocks.size());

    erasuresolutions.Clear();

    // Whether any region rebuilds more blocks than there are recovery blocks
    if (outputcount > recoverypacketmap.size())
    {
      DeleteIncompleteTargetFiles();
      return eRepairNotPossible;
    }

    // Allocate memory buffers for reading and writing data to disk
    if (!AllocateBuffers(memorylimit))
    {
      // Delete all of the partly reconstructed files
      DeleteIncompleteTargetFiles();
      errorlog.RecordIfNone(ecOutOfMemory, "Could not allocate buffer memory");
      return eMemoryError;
    }

    // Build a processor for each region which rebuilds blocks, with its share
    // of the threads, offer it the region's erasures, and solve every matrix
    // before anything is written
    const std::vector<u32> shares = ThreadShares();
    for (size_t index = 0; index < regions.size(); index++)
    {
      RepairRegion &region = regions[index];
      if (!region.outputblocks.empty() && !BuildProcessor(memorylimit, region, shares[index]))
      {
        // Delete all of the partly reconstructed files
        DeleteIncompleteTargetFiles();
        errorlog.RecordIfNone(ecOutOfMemory, "Could not allocate buffer memory");
        return eMemoryError;
      }

      const Result computed = SolveRegion(region, region.processor.get());
      if (computed != eSuccess)
      {
        // Delete all of the partly reconstructed files
        DeleteIncompleteTargetFiles();
        return computed;
      }
    }

    // Blocks copied to the output are copied whole, and otherwise only what
    // the regions span is read
    const bool copies = std::any_of(copyblocks.begin(), copyblocks.end(),
                                    [](const DataBlock *block) {return 0 != block && block->IsSet();});
    u64 blockoffset = 0;
    u64 regionsend = 0;
    if (copies)
    {
      regionsend = blocksize;
    }
    else if (!regions.empty())
    {
      blockoffset = regions.front().offset;
      regionsend = regions.back().offset + regions.back().length;
    }

    // Every block read is read once over each chunk, for every region at once
    u64 totaldata = 0;
    for (const DataBlock *block : readblocks)
      totaldata += 0 != block ? regionsend - blockoffset : 0;
    for (const RepairRegion &region : regions)
      totaldata += region.length * region.recoveryblocks.size();

    // Set the total amount of data to be processed.
    ProgressMeter<u64> progress(totaldata, phProcessing, observer);

    inplacewritten = !inplacefiles.empty();

    while (blockoffset < regionsend)
    {
      // Work out how much data to process this time.
      size_t blocklength = (size_t)std::min((u64)chunksize, regionsend-blockoffset);

      // Read source data, process it through the RS matrix and write it to disk.
      if (!ProcessData(blockoffset, blocklength, progress))
      {
        // Delete all of the partly reconstructed files
        DeleteIncompleteTargetFiles();

        if (IsCancelled())
          return eCancelled;

        errorlog.RecordIfNone(ecProcessorFailed, "Could not rebuild the missing blocks");
        return eFileIOError;
      }

      // Advance to the next offset within each block
      blockoffset += blocklength;

      // Stopping before the last chunk leaves every file partly written
      if (blockoffset < regionsend && IsCancelled())
      {
        // Delete all of the partly reconstructed files
        DeleteIncompleteTargetFiles();
        return eCancelled;
      }
    }

    ReportWritten();

    // The repaired files are scanned into buffers of their own, so the ones
    // the repair read and wrote through are given up first
    for (RepairRegion &region : regions)
      region.processor.reset();
    delete [] (u8*)transferbuffer;
    transferbuffer = 0;
    delete [] (u8*)outputbuffer;
    outputbuffer = 0;

    if (verifyafter)
    {
      // Verify that all of the reconstructed target files are now correct
      ResetScanBuffers(verifylist.size());

      if (!VerifyTargetFiles(basepath) && !IsCancelled())
      {
        // Delete all of the partly reconstructed files
        DeleteIncompleteTargetFiles();

        errorlog.RecordIfNone(ecFileReadFailed, "Could not verify the repaired files");
        return eFileIOError;
      }
    }

    if (!verifyafter || IsCancelled())
    {
      // Close what the skipped pass would have closed
      for (auto *sourcefile : verifylist)
      {
        if (0 == sourcefile)
          continue;

        DiskFile *targetfile = sourcefile->GetTargetFile();
        if (0 != targetfile && targetfile->IsOpen())
          targetfile->Close();
      }
    }

    // Every block has been written, so a cancel now only stops the checking
    // and the rebuilt files are kept
    if (IsCancelled())
      return eCancelled;
  }

  // Are all of the target files now complete?
  if (verifyafter && completefilecount<mainpacket->RecoverableFileCount())
  {
    return eRepairFailed;
  }

  return eSuccess;
}


// The source file the set records under that name, when it has a
// verification packet
Par2RepairerSourceFile *Par2Repairer::FindSourceFile(const std::string &filename) const
{
  auto sf = sourcefilesbyname.find(filename);
  if (sf == sourcefilesbyname.end() || 0 == sf->second->GetVerificationPacket())
    return 0;

  return sf->second;
}

// The CRC32 and MD5 the set records for each block of a file
bool Par2Repairer::GetBlockChecksums(const std::string &filename,
                                    std::vector<u32> *crcs,
                                    std::vector<std::array<u8, 16> > *md5s) const
{
  if (0 != md5s)
    md5s->clear();

  if (0 == crcs)
    return false;

  crcs->clear();

  const Par2RepairerSourceFile *sourcefile = FindSourceFile(filename);
  if (0 == sourcefile)
    return false;

  const VerificationPacket *verificationpacket = sourcefile->GetVerificationPacket();

  const u32 blockcount = verificationpacket->BlockCount();
  crcs->reserve(blockcount);
  if (0 != md5s)
    md5s->reserve(blockcount);

  for (u32 blocknumber=0; blocknumber<blockcount; ++blocknumber)
  {
    const FILEVERIFICATIONENTRY *entry = verificationpacket->VerificationEntry(blocknumber);
    crcs->push_back(entry->crc);
    if (0 != md5s)
    {
      std::array<u8, 16> md5;
      memcpy(md5.data(), entry->hash.hash, md5.size());
      md5s->push_back(md5);
    }
  }

  return true;
}

// Which blocks of a file the last verification found
bool Par2Repairer::GetFoundBlocks(const std::string &filename,
                                  std::vector<bool> *blocks) const
{
  if (0 == blocks)
    return false;

  blocks->clear();

  const Par2RepairerSourceFile *sourcefile = FindSourceFile(filename);
  if (0 == sourcefile)
    return false;

  const VerificationPacket *verificationpacket = sourcefile->GetVerificationPacket();

  const u32 blockcount = verificationpacket->BlockCount();
  const DiskFile *targetfile = sourcefile->GetTargetFile();
  if (0 == targetfile)
    return false;

  blocks->reserve(blockcount);

  // A complete file holds every block where it belongs
  const bool whole = sourcefile->GetCompleteFile() == targetfile;

  auto sourceblock = sourcefile->SourceBlocks();
  for (u32 blocknumber=0; blocknumber<blockcount; ++blocknumber, ++sourceblock)
    blocks->push_back(whole
                      || (sourceblock->IsSet()
                          && sourceblock->GetDiskFile() == targetfile
                          && sourceblock->GetOffset() == blocknumber * blocksize));

  // A file with no block where it belongs says nothing, unless no block of
  // the set was found in it at all
  if (std::find(blocks->begin(), blocks->end(), true) == blocks->end()
      && std::any_of(sourceblocks.begin(), sourceblocks.end(),
                     [targetfile](const DataBlock &block) { return block.GetDiskFile() == targetfile; }))
  {
    blocks->clear();
    return false;
  }

  return true;
}

// What the packets loaded so far describe
bool Par2Repairer::GetSetInfo(Par2SetInfo *info) const
{
  if (0 == info || 0 == mainpacket)
    return false;

  *info = Par2SetInfo();

  memcpy(info->setid.data(), setid.hash, sizeof(setid.hash));
  info->blocksize = blocksize;
  info->datablockcount = sourceblockcount;
  info->recoveryblockcount = (u32)recoverypacketmap.size();
  info->recoverablefilecount = mainpacket->RecoverableFileCount();
  info->otherfilecount = mainpacket->TotalFileCount() - mainpacket->RecoverableFileCount();
  info->datasize = totaldatasize;
  if (creatorpacket)
    info->creator = creatorpacket->Client();

  return true;
}

// List the files the loaded packets describe
bool Par2Repairer::GetFileInfo(std::vector<Par2FileInfo> *files) const
{
  if (0 == files)
    return false;

  files->clear();

  if (0 == mainpacket)
    return false;

  for (const auto *sourcefile : sourcefiles)
  {
    if (0 == sourcefile || 0 == sourcefile->GetDescriptionPacket())
      continue;

    const VerificationPacket *verificationpacket = sourcefile->GetVerificationPacket();

    const DescriptionPacket *descriptionpacket = sourcefile->GetDescriptionPacket();

    Par2FileInfo info;
    info.filename = sourcefile->FileName();
    info.localfilename = sourcefile->TargetFileName();
    info.filesize = descriptionpacket->FileSize();
    info.blockcount = verificationpacket ? verificationpacket->BlockCount() : 0;
    memcpy(info.hashfull.data(), descriptionpacket->HashFull().hash, 16);
    memcpy(info.hash16k.data(), descriptionpacket->Hash16k().hash, 16);

    files->push_back(info);
  }

  return true;
}

// What each renamed file was found as, against what the set calls it
bool Par2Repairer::GetRenamedFiles(std::vector<std::pair<std::string, std::string> > *files) const
{
  if (0 == files)
    return false;

  files->clear();

  for (const auto &rf : renamedlist)
  {
    files->emplace_back(rf.second, rf.first);
  }

  return true;
}

// The files this repair renamed out of the way, which is what par2's own
// purge deletes. Only files par2 renamed itself are listed, never a file the
// caller supplied.
bool Par2Repairer::GetBackupFiles(std::vector<std::string> *files) const
{
  if (0 == files)
    return false;

  files->clear();

  for (auto *bf : backuplist)
  {
    files->push_back(bf->FileName());
  }

  return true;
}

// The numbers behind the last verification
bool Par2Repairer::GetVerifyResult(Par2VerifyResult *result) const
{
  if (0 == result || 0 == mainpacket)
    return false;

  result->completefilecount = completefilecount;
  result->renamedfilecount = renamedfilecount;
  result->damagedfilecount = damagedfilecount;
  result->missingfilecount = missingfilecount;
  result->availableblockcount = availableblockcount;
  result->missingblockcount = missingblockcount;
  result->recoveryblockcount = (u32)recoverypacketmap.size();
  result->recoveryblocksneeded = RecoveryBlocksNeeded();
  result->extrafilesskipped = extrafilesskipped;

  return true;
}

// Accept the caller's word on these blocks
bool Par2Repairer::SetKnownBlocks(const std::string &filename,
                                  const std::vector<KnownBlock> &blocks)
{
  if (blocks.empty())
  {
    knownblocks.erase(filename);
    return true;
  }

  // Checked against the set where it is already known, so that a name or a
  // length which would never be used is refused rather than quietly ignored.
  // Nothing is known before the packets are read, and the check is made again
  // when the blocks come to be used.
  if (!sourcefilesbyname.empty())
  {
    const Par2RepairerSourceFile *sourcefile = FindSourceFile(filename);
    if (0 == sourcefile || blocks.size() != sourcefile->GetVerificationPacket()->BlockCount())
      return false;
  }

  knownblocks[filename] = blocks;
  if (std::find(blocks.begin(), blocks.end(), kbPresent) != blocks.end())
    anyvouched = true;

  return true;
}

// Accept the caller's word on which bytes of this file are damaged
bool Par2Repairer::SetDamagedRanges(const std::string &filename,
                                    const std::vector<Par2ByteRange> &ranges)
{
  if (ranges.empty())
  {
    damagedranges.erase(filename);
    return true;
  }

  if (!sourcefilesbyname.empty() && 0 == FindSourceFile(filename))
    return false;

  damagedranges[filename] = ranges;
  return true;
}

// Whether a range the caller gave lies within the file
bool Par2Repairer::HasDamagedRange(const Par2RepairerSourceFile *sourcefile) const
{
  auto dr = damagedranges.find(sourcefile->FileName());
  if (dr == damagedranges.end())
    return false;

  const u64 filesize = sourcefile->GetDescriptionPacket()->FileSize();
  return std::any_of(dr->second.begin(), dr->second.end(),
                     [filesize](const Par2ByteRange &range) {
                       return range.length > 0 && range.offset < filesize;
                     });
}

// Use the blocks the caller has vouched for instead of scanning the file. The
// same conditions as the aligned scan apply: without a verification packet, or
// if the file is not exactly the right length, nothing can be said about where
// the blocks are.
bool Par2Repairer::TakeKnownBlocks(DiskFile               *diskfile,
                                  Par2RepairerSourceFile *sourcefile,
                                  std::vector<char>      &matched,
                                  std::vector<char>      &searchable,
                                  u32                    &matchcount)
{
  matchcount = 0;

  if (knownblocks.empty() || 0 == sourcefile)
    return false;

  const DescriptionPacket *descriptionpacket = sourcefile->GetDescriptionPacket();
  const VerificationPacket *verificationpacket = sourcefile->GetVerificationPacket();
  if (0 == descriptionpacket || 0 == verificationpacket)
    return false;

  // A source file which has already been matched must not claim its blocks again
  if (0 != sourcefile->GetCompleteFile())
    return false;

  if (diskfile->FileSize() != descriptionpacket->FileSize())
    return false;

  std::map<std::string, std::vector<KnownBlock> >::const_iterator kb =
    knownblocks.find(sourcefile->FileName());
  if (kb == knownblocks.end())
    return false;

  const u32 blockcount = verificationpacket->BlockCount();
  if (0 == blockcount || kb->second.size() != blockcount)
    return false;

  matched.assign(blockcount, 0);
  searchable.assign(blockcount, 0);

  for (u32 blocknumber=0; blocknumber<blockcount; ++blocknumber)
  {
    if (kbPresent == kb->second[blocknumber])
    {
      matched[blocknumber] = 1;
      ++matchcount;
    }
    else if (kbUnknown == kb->second[blocknumber])
    {
      searchable[blocknumber] = 1;
    }
  }

  return true;
}

// How many blocks the verification packet says a source file should have,
// or zero when there is no verification packet for it.
static u32 BlocksNeeded(const Par2RepairerSourceFile *sourcefile)
{
  if (sourcefile == 0 || sourcefile->GetVerificationPacket() == 0)
    return 0;

  return sourcefile->GetVerificationPacket()->BlockCount();
}

// The name the set records for a file, which is the same on every system. A
// file the set does not name has only the name it has on this one.
static std::string ReportedName(const Par2RepairerSourceFile *sourcefile, const std::string &localname)
{
  if (sourcefile == 0 || sourcefile->GetDescriptionPacket() == 0)
    return localname;

  return sourcefile->FileName();
}

// Load packets from the specified PAR2 file, from the other PAR2 files whose
// names are based on it, and from any additional files supplied by the caller.
// Files that have already been loaded are skipped.
bool Par2Repairer::LoadPackets(const std::string &parfilename,
                              const std::vector<std::string> &extrafiles,
                              bool reread,
                              bool *opened)
{
  // Determine the searchpath from the location of the main PAR2 file
  std::string name;
  DiskFile::SplitFilename(parfilename, searchpath, name);

  if (std::find(par2list.begin(), par2list.end(), parfilename) == par2list.end())
    par2list.push_back(parfilename);

  // Load packets from the main PAR2 file, which is the only one reread applies to
  if (!LoadPacketsFromFile(searchpath + name, reread, opened))
    return false;

  // Load packets from other PAR2 files with names based on the original PAR2 file
  if (!LoadPacketsFromOtherFiles(parfilename))
    return false;

  // Load packets from any other PAR2 files whose names are given on the command line
  if (!LoadPacketsFromExtraFiles(extrafiles))
    return false;

  return true;
}

// Work out what the packets loaded so far describe. Rebuilt from scratch each
// time so that it can be called again after more packets have been loaded.
Result Par2Repairer::PreparePackets(void)
{
  ClearLastError();

  sourcefiles.clear();
  sourcefilesbyname.clear();
  sourcefilesbytarget.clear();
  storageresolved = false;

  // Check that the packets are consistent and discard any that are not
  if (!CheckPacketConsistency())
  {
    errorlog.RecordIfNone(ecMainPacketMissing, "The PAR2 files do not describe a set");
    return eInsufficientCriticalData;
  }

  // Use the information in the main packet to get the source files
  // into the correct order and determine their filenames
  if (!CreateSourceFileList())
  {
    errorlog.RecordIfNone(ecInternalError, "Could not build the list of source files");
    return eLogicError;
  }

  // Determine the total number of DataBlocks for the recoverable source files
  // The allocate the DataBlocks and assign them to each source file
  if (!AllocateSourceBlocks())
  {
    errorlog.RecordIfNone(ecInternalError, "Could not allocate the source blocks");
    return eLogicError;
  }

  // The name each source file has on this system, for looking one up by it
  for (auto *sourcefile : sourcefiles)
  {
    if (0 == sourcefile || 0 == sourcefile->GetDescriptionPacket())
      continue;

    sourcefilesbyname.insert(std::make_pair(sourcefile->FileName(), sourcefile));
  }

  // The source file each canonical path belongs to, for finding the one a
  // scanned file is expected to be
  for (auto *sourcefile : sourcefiles)
  {
    if (0 == sourcefile || 0 == sourcefile->GetDescriptionPacket())
      continue;

    sourcefilesbytarget.insert(std::make_pair(DiskFile::GetCanonicalPathname(sourcefile->TargetFileName()), sourcefile));
  }

  if (observer)
  {
    Par2SetInfo info;
    GetSetInfo(&info);

    observer->OnSetInfo(info);
  }

  return eSuccess;
}

// Load the packets from the specified file. reread asks for a file that has
// already been processed to be read again.
bool Par2Repairer::LoadPacketsFromFile(const std::string &filename, bool reread, bool *opened)
{
  if (PacketFileAlreadyLoaded(filename, reread))
    return true;

  PacketFile file;
  file.filename = filename;
  file.diskfile = diskFileMap.Find(filename);

  // If we could not open the file, ignore the error and proceed to the next file
  if (!OpenPacketFile(file))
  {
    if (opened)
      *opened = false;
    return true;
  }

  if (observer)
    observer->OnFile(phLoading, filename);

  ProgressMeter<u64> progress(file.filesize, phLoading, observer);
  ReadPacketFile(file, progress, CheckingPool(), scanmemorylimit);

  AddPacketFile(file);

  return true;
}

// Load packets from several files at once. Each is added to the set once it and
// every file before it have been read, so the first still decides the set.
void Par2Repairer::LoadPacketsFromFiles(const std::vector<std::string> &filenames)
{
  std::vector<std::unique_ptr<PacketFile> > files;
  std::set<std::string> listed;

  u64 totalsize = 0;

  for (const std::string &filename : filenames)
  {
    // A name can be listed twice where *.par2 and *.PAR2 find the same files
    if (!listed.insert(filename).second || PacketFileAlreadyLoaded(filename, false))
      continue;

    std::unique_ptr<PacketFile> file(new PacketFile);
    file->filename = filename;
    file->diskfile = diskFileMap.Find(filename);
    totalsize += DiskFile::GetFileSize(filename);

    files.push_back(std::move(file));
  }

  if (files.empty())
    return;

  ProgressMeter<u64> progress(totalsize, phLoading, observer);
  TaskPool *pool = CheckingPool();
  const size_t budget = scanmemorylimit / FileThreads(files.size());

  std::mutex adding;
  size_t added = 0;

  foreach_parallel(files, FileThreads(files.size()), [&](const std::unique_ptr<PacketFile> &file)
  {
    if (!IsCancelled() && OpenPacketFile(*file))
    {
      ReadPacketFile(*file, progress, pool, budget);
      file->read = true;
    }

    std::lock_guard<std::mutex> lock(adding);
    file->finished = true;

    for (; added < files.size() && files[added]->finished; ++added)
    {
      PacketFile &next = *files[added];
      if (!next.read)
        continue;

      if (observer)
        observer->OnFile(phLoading, next.filename);

      AddPacketFile(next);
    }
  });
}

// Whether a PAR2 file has already been read, unless reread asks for it again
// or a cancel cut the reading of it short
bool Par2Repairer::PacketFileAlreadyLoaded(const std::string &filename, bool reread)
{
  if (reread)
    return false;

  DiskFile *known = diskFileMap.Find(filename);

  if (0 == known)
  {
    // Nor one which was read to its end and held nothing new
    return emptypar2files.count(filename) != 0;
  }

  std::map<const DiskFile*, bool>::const_iterator pf = packetfiles.find(known);
  return pf == packetfiles.end() || pf->second;
}

// Open a PAR2 file to be read
bool Par2Repairer::OpenPacketFile(PacketFile &file)
{
  // Reuse the DiskFile of a known file: packets already loaded from it hold
  // that pointer. Reopening it refreshes the recorded size. The map owns it.
  if (0 != file.diskfile)
  {
    file.diskfile->Close();
  }
  else
  {
    file.created.reset(new DiskFile(&errorlog));
    file.diskfile = file.created.get();
  }

  if (!file.diskfile->Open(file.filename))
    return false;

  file.filesize = file.diskfile->FileSize();
  return true;
}

// Read the packets with a correct hash from an opened PAR2 file. AddPacketFile
// decides which set they belong to.
//
// Packets are found a window at a time, each assumed to end where its header
// says, and a window is read in one go into at most budget bytes and checked
// on the pool. Packets are kept in file order up to the first that fails, and
// the search resumes one byte past it, reusing what was checked beyond it.
void Par2Repairer::ReadPacketFile(PacketFile &file, ProgressMeter<u64> &progress, TaskPool *pool,
                                  size_t budget)
{
  DiskFile *diskfile = file.diskfile;
  const u64 filesize = file.filesize;

  // Bytes counted towards progress
  u64 counted = 0;

  // Where the next packet is searched for from
  u64 offset = 0;

  if (filesize > 0)
  {
    // What the search reads through, at most a quarter of the budget
    const size_t buffersize = (size_t)std::min<u64>(filesize, std::min<u64>(1048576,
                                                    std::max<u64>(65536, budget / 4)));
    std::unique_ptr<u8[]> buffer(new u8[buffersize]);
    const PacketReader reader = {diskfile, filesize, buffer.get(), buffersize};

    const u64    windowbudget = budget > buffersize ? budget - buffersize : 0;
    const size_t windowpackets = pool ? PACKET_WINDOW_PACKETS : 1;
    const u64    threads = pool ? std::min<u64>(pool->ThreadCount(), PACKET_WINDOW_THREADS) : 0;

    std::unique_ptr<u8[]> windowdata;
    size_t windowcapacity = 0;
    u64    windowstart = 0;
    bool   inmemory = false;

    std::vector<FoundPacket> window;
    std::map<u64, FoundPacket> checked;

    // The packet that did not fit in the last window, found by searching from
    // followingfrom
    FoundPacket following;
    u64         followingfrom = 0;
    bool        hasfollowing = false;

    // The streams not in use, one taken for each packet checked
    std::vector<std::unique_ptr<MD5Stream> > streams;
    std::vector<MD5Stream*>                  idle;
    std::mutex                               idlemutex;

    auto check = [&](const size_t i)
    {
      FoundPacket &found = window[i];
      if (found.state != FoundPacket::unchecked)
        return;

      if (IsCancelled())
      {
        found.state = FoundPacket::cancelled;
        return;
      }

      MD5Stream *md5;
      {
        std::lock_guard<std::mutex> lock(idlemutex);

        if (idle.empty())
        {
          streams.push_back(NewMD5Stream(backends));
          idle.push_back(streams.back().get());
        }

        md5 = idle.back();
        idle.pop_back();
      }

      reader.Check(found, inmemory ? &windowdata[(size_t)(found.offset - windowstart)] : 0, *md5);

      std::lock_guard<std::mutex> lock(idlemutex);
      idle.push_back(md5);
    };

    while (!file.cutshort)
    {
      if (offset + sizeof(PACKET_HEADER) <= filesize && IsCancelled())
      {
        file.cutshort = true;
        break;
      }

      window.clear();

      const bool resume = hasfollowing && followingfrom == offset;
      hasfollowing = false;

      u64 next = offset;
      u64 windowbytes = 0;
      while (window.size() < windowpackets)
      {
        FoundPacket found;
        if (resume && window.empty())
        {
          found = std::move(following);
        }
        else
        {
          found.offset = next;
          if (!reader.Find(found.offset, found.header))
            break;
        }

        // Room for a few packets the size of the first for each thread
        if (window.empty())
        {
          windowbytes = std::min<u64>(windowbudget, std::max<u64>(PACKET_WINDOW_MIN_SLOT, found.header.length)
                                                    * threads * SCAN_BATCH_PER_THREAD);
        }
        else if (found.offset + found.header.length - window.front().offset > windowbytes)
        {
          following = std::move(found);
          followingfrom = next;
          hasfollowing = true;
          break;
        }

        const auto earlier = checked.find(found.offset);
        if (earlier != checked.end())
        {
          found = std::move(earlier->second);
          checked.erase(earlier);
        }

        next = found.offset + found.header.length;
        window.push_back(std::move(found));
      }

      if (window.empty())
        break;

      windowstart = window.front().offset;
      const u64 span = next - windowstart;

      inmemory = false;
      if (pool && span <= windowbytes)
      {
        if (windowcapacity < span)
        {
          windowdata.reset();
          windowdata.reset(new u8[(size_t)windowbytes]);
          windowcapacity = (size_t)windowbytes;
        }

        inmemory = diskfile->Read(windowstart, windowdata.get(), (size_t)span);
      }

      // A window not in memory is checked here, through buffer
      if (inmemory)
      {
        TaskPool::Batch batch;
        pool->Submit(batch, 0, window.size(), check);
        pool->Wait(batch);
      }
      else
      {
        for (size_t i = 0; i < window.size(); ++i)
          check(i);
      }

      size_t kept = 0;
      for (; kept < window.size(); ++kept)
      {
        FoundPacket &found = window[kept];

        if (found.state == FoundPacket::cancelled || IsCancelled())
        {
          offset = found.offset;
          file.cutshort = true;
          break;
        }

        if (found.state == FoundPacket::invalid)
        {
          offset = found.offset + 1;
          break;
        }

        LoadedPacket packet;
        if (reader.Load(found, packet))
          file.packets.push_back(std::move(packet));

        offset = found.offset + found.header.length;

        progress.Add(offset - counted);
        counted = offset;
      }

      for (size_t i = kept + 1; i < window.size(); ++i)
      {
        FoundPacket &found = window[i];
        if (found.state == FoundPacket::valid || found.state == FoundPacket::invalid)
          checked.emplace(found.offset, std::move(found));
      }
      checked.erase(checked.begin(), checked.lower_bound(offset));
    }

    const u64 reached = file.cutshort ? offset : filesize;
    if (reached > counted)
      progress.Add(reached - counted);
  }

  // We have finished with the file for now
  diskfile->Close();
}

bool Par2Repairer::PacketReader::Find(u64 &offset, PACKET_HEADER &header) const
{
  // Continue as long as there is at least enough for the packet header
  while (offset + sizeof(PACKET_HEADER) <= filesize)
  {
    // Attempt to read the next packet header
    if (!diskfile->Read(offset, &header, sizeof(header)))
      return false;

    // Does this look like it might be a packet
    if (packet_magic != header.magic)
    {
      offset++;

      // Is there still enough for at least a whole packet header
      while (offset + sizeof(PACKET_HEADER) <= filesize)
      {
        // How much can we read into the buffer
        size_t want = (size_t)std::min((u64)buffersize, filesize-offset);

        // Fill the buffer
        if (!diskfile->Read(offset, buffer, want))
          return false;

        // Scan the buffer for the magic value
        u8 *current = buffer;
        u8 *limit = &buffer[want-sizeof(PACKET_HEADER)];
        while (current <= limit && packet_magic != ((PACKET_HEADER*)current)->magic)
        {
          current++;
        }

        // What file offset did we reach
        offset += current-buffer;

        // Did we find the magic
        if (current <= limit)
        {
          memcpy(&header, current, sizeof(header));
          break;
        }
      }

      // Did we reach the end of the file
      if (offset + sizeof(PACKET_HEADER) > filesize)
        return false;
    }

    // Check the packet length
    if (sizeof(PACKET_HEADER) > header.length || // packet length is too small
        0 != (header.length & 3) ||              // packet length is not a multiple of 4
        filesize < offset + header.length)       // packet would extend beyond the end of the file
    {
      offset++;
      continue;
    }

    return true;
  }

  return false;
}

void Par2Repairer::PacketReader::Check(FoundPacket &found, const u8 *data, MD5Stream &md5) const
{
  const u64 offset = found.offset;
  const PACKET_HEADER &header = found.header;

  // Compute the MD5 Hash of the packet
  md5.Reset();
  md5.Update(&header.setid, sizeof(header)-offsetof(PACKET_HEADER, setid));

  // How much more do I need to read to get the whole packet
  u64 current = offset+sizeof(PACKET_HEADER);
  u64 limit = offset+header.length;

  if (data)
  {
    md5.Update(data + sizeof(PACKET_HEADER), (size_t)(header.length - sizeof(PACKET_HEADER)));
    current = limit;
  }

  while (current < limit)
  {
    size_t want = (size_t)std::min((u64)buffersize, limit-current);

    if (!diskfile->Read(current, buffer, want))
      break;

    md5.Update(buffer, want);

    current += want;
  }

  // Did the whole packet get processed
  if (current<limit)
  {
    found.state = FoundPacket::invalid;
    return;
  }

  // Check the calculated packet hash against the value in the header
  MD5Hash hash;
  md5.Final(hash.hash);
  found.state = hash == header.hash ? FoundPacket::valid : FoundPacket::invalid;
}

bool Par2Repairer::PacketReader::Load(const FoundPacket &found, LoadedPacket &packet) const
{
  const u64 offset = found.offset;
  PACKET_HEADER header = found.header;

  packet.setid = header.setid;

  if (recoveryblockpacket_type == header.type)
  {
    packet.recovery.reset(new RecoveryPacket);
    return packet.recovery->Load(diskfile, offset, header);
  }
  else if (fileverificationpacket_type == header.type)
  {
    packet.verification.reset(new VerificationPacket);
    return packet.verification->Load(diskfile, offset, header);
  }
  else if (filedescriptionpacket_type == header.type)
  {
    packet.description.reset(new DescriptionPacket);
    return packet.description->Load(diskfile, offset, header);
  }
  else if (mainpacket_type == header.type)
  {
    packet.main.reset(new MainPacket);
    return packet.main->Load(diskfile, offset, header);
  }
  else if (creatorpacket_type == header.type)
  {
    packet.creator.reset(new CreatorPacket);
    return packet.creator->Load(diskfile, offset, header);
  }
  else if (unicodefilenamepacket_type == header.type)
  {
    packet.unicodename.reset(new UnicodeFilenamePacket);
    return packet.unicodename->Load(diskfile, offset, header);
  }

  return false;
}

// Add the packets read from a PAR2 file to the set, and remember the file
void Par2Repairer::AddPacketFile(PacketFile &file)
{
  // How many useable packets have we found
  u32 packets = 0;

  // How many recovery packets were there
  u32 recoverypackets = 0;

  for (LoadedPacket &packet : file.packets)
  {
    // If this is the first packet that we have found then record the setid
    if (firstpacket)
    {
      setid = packet.setid;
      firstpacket = false;
    }

    // Is the packet from the correct set
    if (setid != packet.setid)
      continue;

    if (packet.recovery)
    {
      if (AddRecoveryPacket(packet.recovery.release()))
      {
        recoverypackets++;
        packets++;
      }
    }
    else if (packet.verification)
    {
      if (AddVerificationPacket(packet.verification.release()))
        packets++;
    }
    else if (packet.description)
    {
      if (AddDescriptionPacket(packet.description.release()))
        packets++;
    }
    else if (packet.main)
    {
      if (AddMainPacket(packet.main.release()))
        packets++;
    }
    else if (packet.creator)
    {
      if (AddCreatorPacket(packet.creator.release()))
        packets++;
    }
    else if (packet.unicodename)
    {
      if (AddUnicodeFilenamePacket(packet.unicodename.release(), file.filename))
        packets++;
    }
  }

  file.packets.clear();

  // Did we actually find any interesting packets
  packetsloaded += packets;

  if (packets > 0)
  {
    // Remember that the file was processed
    if (file.created)
    {
      bool success = diskFileMap.Insert(file.created.release());
      assert(success);
      (void)success;
    }

    packetfiles[file.diskfile] = !file.cutshort;
  }
  else if (file.created)
  {
    // Remembered by name only
    if (!file.cutshort)
      emptypar2files.insert(file.filename);
  }
  else
  {
    packetfiles[file.diskfile] = !file.cutshort;
  }

  if (observer)
  {
    Par2FileResult result;
    result.filename = file.filename;
    result.localfilename = file.filename;
    result.exists = true;
    result.filesize = file.filesize;
    result.blocksfound = recoverypackets;
    result.packetsfound = packets;

    observer->OnFileDone(phLoading, result);
  }
}

// Add a recovery packet
bool Par2Repairer::AddRecoveryPacket(RecoveryPacket *packet)
{
  // What is the exponent value of this recovery packet
  u32 exponent = packet->Exponent();

  // Try to insert the new packet into the recovery packet map
  std::pair<std::map<u32,RecoveryPacket*>::const_iterator, bool> location = recoverypacketmap.insert(std::pair<u32,RecoveryPacket*>(exponent, packet));

  // Did the insert fail
  if (!location.second)
  {
    // The packet must be a duplicate of one we already have
    delete packet;
    return false;
  }

  return true;
}

// Add a file description packet
bool Par2Repairer::AddDescriptionPacket(DescriptionPacket *packet)
{
  // What is the fileid
  const MD5Hash &fileid = packet->FileId();

  // Look up the fileid in the source file map for an existing source file entry
  std::map<MD5Hash, Par2RepairerSourceFile*>::iterator sfmi = sourcefilemap.find(fileid);
  Par2RepairerSourceFile *sourcefile = (sfmi == sourcefilemap.end()) ? 0 :sfmi->second;

  // Was there an existing source file
  if (sourcefile)
  {
    // Does the source file already have a description packet
    if (sourcefile->GetDescriptionPacket())
    {
      // Yes. We don't need another copy
      delete packet;
      return false;
    }
    else
    {
      // No. Store the packet in the source file
      sourcefile->SetDescriptionPacket(packet);
      return true;
    }
  }
  else
  {
    // Create a new source file for the packet
    sourcefile = new Par2RepairerSourceFile(packet, NULL);

    // Record the source file in the source file map
    sourcefilemap.insert(std::pair<MD5Hash, Par2RepairerSourceFile*>(fileid, sourcefile));

    return true;
  }
}

// Add a file verification packet
bool Par2Repairer::AddVerificationPacket(VerificationPacket *packet)
{
  // What is the fileid
  const MD5Hash &fileid = packet->FileId();

  // Look up the fileid in the source file map for an existing source file entry
  std::map<MD5Hash, Par2RepairerSourceFile*>::iterator sfmi = sourcefilemap.find(fileid);
  Par2RepairerSourceFile *sourcefile = (sfmi == sourcefilemap.end()) ? 0 :sfmi->second;

  // Was there an existing source file
  if (sourcefile)
  {
    // Does the source file already have a verification packet
    if (sourcefile->GetVerificationPacket())
    {
      // Yes. We don't need another copy.
      delete packet;
      return false;
    }
    else
    {
      // No. Store the packet in the source file
      sourcefile->SetVerificationPacket(packet);

      return true;
    }
  }
  else
  {
    // Create a new source file for the packet
    sourcefile = new Par2RepairerSourceFile(NULL, packet);

    // Record the source file in the source file map
    sourcefilemap.insert(std::pair<MD5Hash, Par2RepairerSourceFile*>(fileid, sourcefile));

    return true;
  }
}

// Add the main packet
bool Par2Repairer::AddMainPacket(MainPacket *packet)
{
  // Do we already have a main packet
  if (0 != mainpacket)
  {
    delete packet;
    return false;
  }

  mainpacket = packet;

  return true;
}

// Add the creator packet
bool Par2Repairer::AddCreatorPacket(CreatorPacket *packet)
{
  // Do we already have a creator packet
  if (0 != creatorpacket)
  {
    delete packet;
    return false;
  }

  creatorpacket = packet;

  return true;
}

// Add a unicode filename packet
bool Par2Repairer::AddUnicodeFilenamePacket(UnicodeFilenamePacket *packet, const std::string &filename)
{
  // What is the fileid
  const MD5Hash &fileid = packet->FileId();

  // Look up the fileid in the source file map for an existing source file entry
  std::map<MD5Hash, Par2RepairerSourceFile*>::iterator sfmi = sourcefilemap.find(fileid);
  Par2RepairerSourceFile *sourcefile = (sfmi == sourcefilemap.end()) ? 0 :sfmi->second;

  // Does the source file already have a unicode filename packet
  if (sourcefile && sourcefile->GetUnicodeFilenamePacket())
  {
    // Yes. We don't need another copy.
    delete packet;
    return false;
  }

  if (!sourcefile)
  {
    // Create a new source file for the packet
    sourcefile = new Par2RepairerSourceFile(NULL, NULL);

    // Record the source file in the source file map
    sourcefilemap.insert(std::pair<MD5Hash, Par2RepairerSourceFile*>(fileid, sourcefile));
  }

  // A name which is not UTF-16 is kept, so that the other copies of the packet
  // are not read, and the name in the description packet is used instead
  sourcefile->SetUnicodeFilenamePacket(packet);

  if (packet->FileName().empty())
  {
    errorlog.Warn(wcPacketDiscarded,
                  "Unicode filename packet which does not hold UTF-16 discarded",
                  filename);
    return false;
  }

  return true;
}

// Load packets from other PAR2 files with names based on the original PAR2 file
bool Par2Repairer::LoadPacketsFromOtherFiles(std::string filename)
{
  // Split the original PAR2 filename into path and name parts
  std::string path;
  std::string name;
  DiskFile::SplitFilename(filename, path, name);

  std::string::size_type where;

  // Trim ".par2" off of the end original name

  // Look for the last "." in the filename
  while (std::string::npos != (where = name.find_last_of('.')))
  {
    // Trim what follows the last .
    std::string tail = name.substr(where+1);
    name = name.substr(0,where);

    // Was what followed the last "." "par2"
    if (0 == stricmp(tail.c_str(), "par2"))
      break;
  }

  // If what is left ends in ".volNNN-NNN" or ".volNNN+NNN" strip that as well

  // Is there another "."
  if (std::string::npos != (where = name.find_last_of('.')))
  {
    // What follows the "."
    std::string tail = name.substr(where+1);

    // Scan what follows the last "." to see of it matches vol123-456 or vol123+456
    int n = 0;
    std::string::const_iterator p;
    for (p=tail.begin(); p!=tail.end(); ++p)
    {
      char ch = *p;

      if (0 == n)
      {
        if (tolower(ch) == 'v') { n++; } else { break; }
      }
      else if (1 == n)
      {
        if (tolower(ch) == 'o') { n++; } else { break; }
      }
      else if (2 == n)
      {
        if (tolower(ch) == 'l') { n++; } else { break; }
      }
      else if (3 == n)
      {
        if (isdigit(ch)) {} else if (ch == '-' || ch == '+') { n++; } else { break; }
      }
      else if (4 == n)
      {
        if (isdigit(ch)) {} else { break; }
      }
    }

    // If we matched then retain only what precedes the "."
    if (p == tail.end())
    {
      name = name.substr(0,where);
    }
  }

  // Find files called "*.par2" or "name.*.par2"

  {
    const std::set<std::string> known(par2list.begin(), par2list.end());
    auto listed = [&](const std::string &file) {return known.count(file) != 0;};

    std::string wildcard = name.empty() ? "*.par2" : name + ".*.par2";
    std::unique_ptr< std::list<std::string> > files(
					DiskFile::FindFiles(path, wildcard, false)
					);
    files->remove_if(listed);
    par2list.splice(par2list.end(), *files);

    std::string wildcardu = name.empty() ? "*.PAR2" : name + ".*.PAR2";
    std::unique_ptr< std::list<std::string> > filesu(
					 DiskFile::FindFiles(path, wildcardu, false)
					 );
    filesu->remove_if(listed);
    par2list.splice(par2list.end(), *filesu);

    // Load packets from each file that was found
    LoadPacketsFromFiles(std::vector<std::string>(par2list.begin(), par2list.end()));

    // delete files;  Taken care of by unique_ptr<>
    // delete filesu;
  }

  return true;
}

// Load packets from any other PAR2 files whose names are given on the command line
bool Par2Repairer::LoadPacketsFromExtraFiles(const std::vector<std::string> &extrafiles)
{
  // Those with a .par2 / .PAR2 / .Par2 extension
  std::vector<std::string> par2files;
  std::copy_if(extrafiles.begin(), extrafiles.end(), std::back_inserter(par2files),
               [](const std::string &filename) {return IsPar2Filename(filename);});

  LoadPacketsFromFiles(par2files);

  return true;
}

// Check that the packets are consistent and discard any that are not
bool Par2Repairer::CheckPacketConsistency(void)
{
  // Do we have a main packet
  if (0 == mainpacket)
  {
    // If we don't have a main packet, then there is nothing more that we can do.
    // We cannot verify or repair any files.

    return false;
  }

  // Remember the block size from the main packet
  blocksize = mainpacket->BlockSize();

  // Check that the recovery blocks have the correct amount of data
  // and discard any that don't
  {
    std::map<u32,RecoveryPacket*>::iterator rp = recoverypacketmap.begin();
    while (rp != recoverypacketmap.end())
    {
      if (rp->second->BlockSize() == blocksize)
      {
        ++rp;
      }
      else
      {
        {
          std::ostringstream message;
          message << "Incorrect sized recovery block for exponent " << rp->second->Exponent() << " discarded";
          errorlog.Warn(wcPacketDiscarded, message.str());
        }

        delete rp->second;
        std::map<u32,RecoveryPacket*>::iterator x = rp++;
        recoverypacketmap.erase(x);
      }
    }
  }

  // Check for source files that have no description packet or where the
  // verification packet has the wrong number of entries and discard them.
  {
    std::map<MD5Hash, Par2RepairerSourceFile*>::iterator sf = sourcefilemap.begin();
    while (sf != sourcefilemap.end())
    {
      // Do we have a description packet
      DescriptionPacket *descriptionpacket = sf->second->GetDescriptionPacket();
      if (descriptionpacket == 0)
      {
        // No description packet yet. It is kept for one which arrives in a
        // later file, and left out of the set until then.
        ++sf;

        continue;
      }

      // Compute and store the block count from the filesize and blocksize
      if (!sf->second->SetBlockCount(blocksize))
      {
        errorlog.Warn(wcPacketDiscarded,
                      "Too many blocks in source file \"" + sf->second->FileName() + "\" discarded",
                      sf->second->FileName());

        delete sf->second;
        std::map<MD5Hash, Par2RepairerSourceFile*>::iterator x = sf++;
        sourcefilemap.erase(x);

        continue;
      }

      // Do we have a verification packet
      VerificationPacket *verificationpacket = sf->second->GetVerificationPacket();
      if (verificationpacket == 0)
      {
        // No verification packet

        // That is ok, but we won't be able to use block verification.

        // Proceed to the next file.
        ++sf;

        continue;
      }

      // Compare the calculated block count with the verification packet.
      if (sf->second->BlockCount() != verificationpacket->BlockCount())
      {
        // The block counts are different!

        errorlog.Warn(wcPacketDiscarded,
                      "Incorrectly sized verification packet for \"" + sf->second->FileName() + "\" discarded",
                      sf->second->FileName());

        // Discard the source file

        delete sf->second;
        std::map<MD5Hash, Par2RepairerSourceFile*>::iterator x = sf++;
        sourcefilemap.erase(x);

        continue;
      }

      // Everything is ok.

      // Proceed to the next file
      ++sf;
    }
  }

  return true;
}

// Use the information in the main packet to get the source files
// into the correct order and determine their filenames
bool Par2Repairer::CreateSourceFileList(void)
{
  // The directories are read as they are before anything is repaired
  FilenameMatcher matcher;

  // For each FileId entry in the main packet
  for (u32 filenumber=0; filenumber<mainpacket->TotalFileCount(); filenumber++)
  {
    const MD5Hash &fileid = mainpacket->FileId(filenumber);

    // Look up the fileid in the source file map
    std::map<MD5Hash, Par2RepairerSourceFile*>::iterator sfmi = sourcefilemap.find(fileid);
    Par2RepairerSourceFile *sourcefile = (sfmi == sourcefilemap.end() || 0 == sfmi->second->GetDescriptionPacket()) ? 0 : sfmi->second;

    if (sourcefile)
    {
      sourcefile->ComputeTargetFileName(basepath, matcher, &errorlog);
    }

    sourcefiles.push_back(sourcefile);
  }

  return true;
}

// Determine the total number of DataBlocks for the recoverable source files
// The allocate the DataBlocks and assign them to each source file
bool Par2Repairer::AllocateSourceBlocks(void)
{
  sourceblockcount = 0;

  u32 filenumber = 0;
  std::vector<Par2RepairerSourceFile*>::iterator sf = sourcefiles.begin();

  // For each recoverable source file
  while (filenumber < mainpacket->RecoverableFileCount() && sf != sourcefiles.end())
  {
    // Do we have a source file
    Par2RepairerSourceFile *sourcefile = *sf;
    if (sourcefile)
    {
      u32 blockcount = sourcefile->BlockCount();
      if (blockcount > ((u32)~0) - sourceblockcount)
      {
        errorlog.Record(ecTooManySourceBlocks, "Too many source blocks in the recovery set");
        return false;
      }

      sourceblockcount += blockcount;
    }
    else
    {
      // No details for this source file so we don't know what the
      // total number of source blocks is
      //      sourceblockcount = 0;
      //      break;
    }

    ++sf;
    ++filenumber;
  }

  // Did we determine the total number of source blocks
  if (sourceblockcount > 0)
  {
    // Yes.

    // Allocate all of the Source and Target DataBlocks (which will be used
    // to read and write data to disk).

    sourceblocks.resize(sourceblockcount);
    targetblocks.resize(sourceblockcount);

    // Which DataBlocks will be allocated first
    std::vector<DataBlock>::iterator sourceblock = sourceblocks.begin();
    std::vector<DataBlock>::iterator targetblock = targetblocks.begin();

    u64 totalsize = 0;
    u32 blocknumber = 0;

    filenumber = 0;
    sf = sourcefiles.begin();

    while (filenumber < mainpacket->RecoverableFileCount() && sf != sourcefiles.end())
    {
      Par2RepairerSourceFile *sourcefile = *sf;

      if (sourcefile)
      {
        totalsize += sourcefile->GetDescriptionPacket()->FileSize();
        u32 blockcount = sourcefile->BlockCount();

        // Allocate the source and target DataBlocks to the sourcefile
        sourcefile->SetBlocks(blocknumber, blockcount, sourceblock, targetblock, blocksize);

        blocknumber += blockcount;

        sourceblock += blockcount;
        targetblock += blockcount;
      }

      ++sf;
      ++filenumber;
    }

    blocksallocated = true;
    totaldatasize = totalsize;
  }

  return true;
}

// Create a verification hash table for all files for which we have not
// found a complete version of the file and for which we have
// a verification packet
bool Par2Repairer::PrepareVerificationHashTable(void)
{
  if (observer && verbosity >= vbDebug)
    observer->OnDetail(vbDebug, "[DEBUG] Prepare verification hashtable");

  // Choose a size for the hash table
  verificationhashtable.SetLimit(sourceblockcount);

  // Will any files be block verifiable
  blockverifiable = false;

  // For each source file
  std::vector<Par2RepairerSourceFile*>::iterator sf = sourcefiles.begin();
  while (sf != sourcefiles.end())
  {
    // Get the source file
    Par2RepairerSourceFile *sourcefile = *sf;

    if (sourcefile)
    {
      // Do we have a verification packet
      if (0 != sourcefile->GetVerificationPacket())
      {
        // Yes. Load the verification entries into the hash table
        verificationhashtable.Load(sourcefile, blocksize);

        blockverifiable = true;
      }
      else
      {
        // No. We can only check the whole file
        unverifiablesourcefiles.push_back(sourcefile);
      }
    }

    ++sf;
  }

  return true;
}

// Compute the table for the sliding CRC computation
bool Par2Repairer::ComputeWindowTable(void)
{
  if (observer && verbosity >= vbDebug)
    observer->OnDetail(vbDebug, "[DEBUG] compute window table");

  if (blockverifiable)
  {
    GenerateWindowTable(blocksize, windowtable);
  }

  return true;
}

static bool SortSourceFilesByFileName(Par2RepairerSourceFile *low,
                                      Par2RepairerSourceFile *high)
{
  return low->TargetFileName() < high->TargetFileName();
}

// Attempt to verify all of the source files
bool Par2Repairer::VerifySourceFiles(const std::string &basepath, std::vector<std::string>& extrafiles)
{
  std::atomic<bool> finalresult(true);

  // Created a sorted list of the source files and verify them in that
  // order rather than the order they are in the main packet.
  std::vector<Par2RepairerSourceFile*> sortedfiles;

  u32 filenumber = 0;
  std::vector<Par2RepairerSourceFile*>::iterator sf = sourcefiles.begin();

  u64 mttotalsize = 0;

  while (sf != sourcefiles.end())
  {
    // Do we have a source file
    Par2RepairerSourceFile *sourcefile = *sf;
    if (sourcefile)
    {
      sortedfiles.push_back(sourcefile);
      // Total filesizes for mt-progress line
      sourcefile->SetDiskFileSize();
      mttotalsize += sourcefile->DiskFileSize();
     }
    else
    {
      // Was this one of the recoverable files
      if (filenumber < mainpacket->RecoverableFileCount())
      {
        {
          std::ostringstream message;
          message << "No details available for recoverable file number " << filenumber+1;
          errorlog.Record(ecFileDescriptionMissing, message.str());
        }

        // Set error but let verification of other files continue
        finalresult = false;
      }
      else
      {
      }
    }

    ++filenumber;
    ++sf;
  }

  std::sort(sortedfiles.begin(), sortedfiles.end(), SortSourceFilesByFileName);
  ProgressMeter<u64> progress(mttotalsize, phScanning, observer);

  // Start verifying the files
  foreach_parallel(sortedfiles, FileThreads(sortedfiles.size()), [&](Par2RepairerSourceFile *sourcefile)
  {
    if (IsCancelled())
      return;

    // What filename does the file use
    const std::string& file = sourcefile->TargetFileName();
    const std::string& name = DiskFile::SplitRelativeFilename(file, basepath);
    const std::string& target_pathname = DiskFile::GetCanonicalPathname(file);

    if (observer && verbosity >= vbDebug)
    {
      observer->OnDetail(vbDebug, "[DEBUG] VerifySourceFiles ----\n"
                                  "[DEBUG] file: " + file + "\n"
                                  "[DEBUG] name: " + name + "\n"
                                  "[DEBUG] targ: " + target_pathname);
    }

    // if the target file is in the list of extra files, we remove it
    // from the extra files.
    {
      std::lock_guard<std::mutex> lock(extraFilesMutex);
      std::vector<std::string>::iterator it = extrafiles.begin();
      for (; it != extrafiles.end(); ++it)
      {
	const std::string& e = *it;
	const std::string& extra_pathname = e;
	if (!extra_pathname.compare(target_pathname))
	{
	  extrafiles.erase(it);
	  break;
	}
      }
    }

    DiskFile *diskfile = OpenSourceFile(sourcefile, file);

    // Does the target file exist
    if (0 == diskfile)
    {
      // One under another name the set gives it is found by the scan of the
      // extra files, and renamed by a repair, unless it is stored
      if (!sourcefile->IsStored())
      {
        std::lock_guard<std::mutex> lock(extraFilesMutex);
        for (const auto &other : sourcefile->OtherFileNames())
        {
          const std::string pathname = DiskFile::GetCanonicalPathname(other);
          if (DiskFile::FileExists(pathname) &&
              std::find(extrafiles.begin(), extrafiles.end(), pathname) == extrafiles.end())
          {
            extrafiles.push_back(pathname);
            othernamedfiles[pathname] = sourcefile;
          }
        }
      }

      if (observer)
      {
        Par2FileResult result;
        result.filename = ReportedName(sourcefile, name);
        result.localfilename = file;
        result.target = true;
        result.blocksneeded = BlocksNeeded(sourcefile);

        observer->OnFile(progress.GetPhase(), result.filename);
        observer->OnFileDone(progress.GetPhase(), result);
      }

      return;
    }

    // Remember that we have processed this file. Two source files of the set
    // may name the same one, and the insert is what settles which thread gets
    // it.
    bool claimed;
    {
      std::lock_guard<std::mutex> lock(diskFileMapMutex);
      claimed = diskFileMap.Insert(diskfile);
    }

    if (!claimed)
    {
      // The file has already been used!
      diskfile->Close();
      delete diskfile;

      errorlog.Record(ecDuplicateSourceFile, "The set names this file more than once", file);

      if (observer)
      {
        Par2FileResult result;
        result.filename = ReportedName(sourcefile, name);
        result.localfilename = file;
        result.exists = true;
        result.target = true;
        result.blocksneeded = BlocksNeeded(sourcefile);

        observer->OnFile(progress.GetPhase(), result.filename);
        observer->OnFileDone(progress.GetPhase(), result);
      }

      finalresult = false;

      return;
    }

    // Yes. Record that fact.
    sourcefile->SetTargetExists(true);

    // Remember that the DiskFile is the target file
    sourcefile->SetTargetFile(diskfile);

    // Do the actual verification
    if (!VerifyDataFile(diskfile, sourcefile, basepath, progress))
      finalresult = false;

    // We have finished with the file for now
    diskfile->Close();
  });

  // Find out how much data we have found
  UpdateVerificationResults();

  return finalresult;
}

// Scan any extra files specified on the command line
bool Par2Repairer::VerifyExtraFiles(const std::vector<std::string> &extrafiles, const std::string &basepath, const bool renameonly)
{
  if (completefilecount < mainpacket->RecoverableFileCount())
  {
    // Total size of extra files for mt-progress line
    u64 mttotalextrasize = 0;
    for (size_t i=0; i<extrafiles.size(); ++i)
      mttotalextrasize += DiskFile::GetFileSize(extrafiles[i]);

    ProgressMeter<u64> progress(mttotalextrasize, phScanning, observer);

    foreach_parallel(extrafiles, FileThreads(extrafiles.size()), [&](const std::string &extrafile)
    {
      if (IsCancelled())
        return;

      std::string filename = extrafile;

      // If the filename does not have a .par2 / .PAR2 / .Par2 extension we are interested in it.
      if (!IsPar2Filename(filename))
      {
        filename = DiskFile::GetCanonicalPathname(filename);

        // Never the path of a stored file
        auto expected = sourcefilesbytarget.find(filename);
        if (expected != sourcefilesbytarget.end() && expected->second->IsStored())
          return;

        // Has this file already been dealt with
        bool b;
        {
          std::lock_guard<std::mutex> lock(diskFileMapMutex);
          b = diskFileMap.Find(filename) == 0;
        }
        if (b)
        {
          auto *diskfile = new DiskFile(&errorlog);

          // Does the file exist
          if (!diskfile->Open(filename))
          {
            delete diskfile;
            return;
          }

          // Remember that we have processed this file. Another thread may be
          // scanning the same one, and the insert is what settles which gets
          // it.
          bool claimed;
          {
            std::lock_guard<std::mutex> lock(diskFileMapMutex);
            claimed = diskFileMap.Insert(diskfile);
          }

          if (!claimed)
          {
            diskfile->Close();
            delete diskfile;
            return;
          }

          // Do the actual verification
          VerifyDataFile(diskfile, 0, basepath, progress, renameonly);
          // Ignore errors

          // We have finished with the file for now
          diskfile->Close();
        }
      }
    });
  }
  // Find out how much data we have found
  UpdateVerificationResults();

  return true;
}

// Attempt to match the data in the DiskFile with the source file
bool Par2Repairer::VerifyDataFile(DiskFile *diskfile, Par2RepairerSourceFile *sourcefile, const std::string &basepath, ProgressMeter<u64> &progress, const bool renameonly)
{
  std::string localname;
  DiskFile::SplitRelativeFilename(diskfile->FileName(), basepath, localname);

  // An extra file the set does not name keeps the name it has on disk for
  // both reports, even where the scan goes on to find it is a file of the set.
  const std::string name = ReportedName(sourcefile, localname);

  if (observer)
    observer->OnFile(progress.GetPhase(), name);

  Par2FileResult result;
  result.filename = name;
  result.localfilename = diskfile->FileName();
  result.exists = true;
  result.filesize = diskfile->FileSize();
  result.target = sourcefile != 0;

  const bool matched = MatchDataFile(diskfile, sourcefile, basepath, progress, renameonly, result);

  result.blocksneeded = BlocksNeeded(sourcefile);

  // The file the blocks were found to belong to, when there is just one
  if (sourcefile != 0 && (result.blocksfound > 0 || result.complete) && !result.severalfiles)
  {
    result.matchedfilename = sourcefile->FileName();
    result.matchedlocalfilename = sourcefile->TargetFileName();
  }

  if (observer)
    observer->OnFileDone(progress.GetPhase(), result);

  return matched;
}

bool Par2Repairer::MatchDataFile(DiskFile *diskfile, Par2RepairerSourceFile *&sourcefile, const std::string &basepath, ProgressMeter<u64> &progress, const bool renameonly, Par2FileResult &result)
{
  MatchType matchtype; // What type of match was made
  MD5Hash hashfull{};  // The MD5 Hash of the whole file
  MD5Hash hash16k{};   // The MD5 Hash of the files 16k of the file

  // Are there any files that can be verified at the block level
  if (blockverifiable)
  {
    // Scan the file at the block level.

    if (!ScanDataFile(diskfile,   // [in]      The file to scan
                      basepath,
                      progress,
                      renameonly, // [in]      Only look for perfect matches
                      sourcefile, // [in/out]  Modified in the match is for another source file
                      matchtype,  // [out]
                      hashfull,   // [out]
                      hash16k,    // [out]
                      result))    // [out]
      return false;

    switch (matchtype)
    {
      case eNoMatch:
        // No data was found at all.

        // Continue to next test.
        break;
      case ePartialMatch:
        {
          // We found some data.

          // Return them.
          return true;
        }
        break;
      case eFullMatch:
        {
          // We found a perfect match.

          sourcefile->SetCompleteFile(diskfile);

          // Return the match
          return true;
        }
        break;
    }
  }

  // We did not find a match for any blocks of data within the file, but if
  // there are any files for which we did not have a verification packet
  // we can try a simple match of the hash for the whole file.

  // Are there any files that cannot be verified at the block level
  if (!unverifiablesourcefiles.empty())
  {
    // Would we have already computed the file hashes
    if (!blockverifiable)
    {
      u64 filesize = diskfile->FileSize();

      size_t buffersize = 1024*1024;
      if (buffersize > std::min(blocksize, filesize))
        buffersize = (size_t)std::min(blocksize, filesize);

      char *buffer = new char[buffersize];

      u64 offset = 0;

      FileHasher filehasher(backends);

      while (offset < filesize)
      {
        size_t want = (size_t)std::min((u64)buffersize, filesize-offset);

        if (!diskfile->Read(offset, buffer, want))
        {
          delete [] buffer;
          return false;
        }

        filehasher.Update(offset, buffer, want);

        offset += want;
      }

      delete [] buffer;

      filehasher.GetHashes(filesize, hashfull, hash16k);
    }

    // Remember which file we wanted to match
    Par2RepairerSourceFile *originalsourcefile = sourcefile;

    std::list<Par2RepairerSourceFile*>::iterator sf = unverifiablesourcefiles.begin();

    // Compare the hash values of each source file for a match
    while (sf != unverifiablesourcefiles.end())
    {
      sourcefile = *sf;

      // Does the file match
      if (sourcefile->GetCompleteFile() == 0 &&
          (!sourcefile->IsStored() || sourcefile->GetTargetFile() == diskfile) &&
          diskfile->FileSize() == sourcefile->GetDescriptionPacket()->FileSize() &&
          hash16k == sourcefile->GetDescriptionPacket()->Hash16k() &&
          hashfull == sourcefile->GetDescriptionPacket()->HashFull())
      {
        result.complete = true;

        // Record that we have a perfect match for this source file
        sourcefile->SetCompleteFile(diskfile);

        if (blocksallocated)
        {
          // Allocate all of the DataBlocks for the source file to the DiskFile

          u64 offset = 0;
          u64 filesize = sourcefile->GetDescriptionPacket()->FileSize();

          std::vector<DataBlock>::iterator sb = sourcefile->SourceBlocks();

          while (offset < filesize)
          {
            DataBlock &datablock = *sb;

            datablock.SetLocation(diskfile, offset);
            datablock.SetLength(std::min(blocksize, filesize-offset));

            offset += blocksize;
            ++sb;
          }
        }

        // Return the match
        return true;
      }

      ++sf;
    }

    // None of them matched
    sourcefile = originalsourcefile;
  }

  return true;
}

// Check every block of a source file at the offset where it is expected to be.
bool Par2Repairer::ScanDataFileAligned(DiskFile               *diskfile,   // [in]
                                       ProgressMeter<u64>     &progress,   // [in]
                                       Par2RepairerSourceFile *sourcefile, // [in]
                                       std::vector<char>      &matched,    // [out]
                                       u32                    &matchcount, // [out]
                                       MD5Hash                &hashfull,   // [out]
                                       MD5Hash                &hash16k)    // [out]
{
  matchcount = 0;

  // We must know which source file the data is supposed to belong to
  if (0 == sourcefile)
    return false;

  VerificationPacket *verificationpacket = sourcefile->GetVerificationPacket();
  if (0 == verificationpacket)
    return false;

  // A source file which has already been matched must not claim its blocks again
  if (0 != sourcefile->GetCompleteFile())
    return false;

  // Unless the file is exactly the right length it cannot be a perfect match
  const u64 filesize = sourcefile->GetDescriptionPacket()->FileSize();
  if (diskfile->FileSize() != filesize)
    return false;

  const u32 blockcount = verificationpacket->BlockCount();
  if (0 == blockcount)
    return false;

  // A single thread gains nothing from checking the blocks up front, and a
  // damaged file would then be read a second time by the scan below
  if (!blockpool || blockpool->ThreadCount() < 2
      || scanbuffers.Count() < 2 || scanbuffers.Size() < blocksize)
    return false;

  matched.assign(blockcount, 0);

  // The files being scanned at once share the pool's threads and the buffers
  // they read into, so a file left scanning on its own reads as far ahead as
  // the whole pool can keep up with
  struct ActiveReader
  {
    explicit ActiveReader(std::atomic<u32> &count) : count(count) {++count;}
    ~ActiveReader(void) {--count;}
    std::atomic<u32> &count;
  } active(activereaders);

  FileHasher filehasher(backends, fullhash);

  const size_t slots = scanbuffers.Count();
  const u32    batchblocks = (u32)(scanbuffers.Size() / blocksize);

  std::unique_ptr<TaskPool::Batch[]> batches(new TaskPool::Batch[slots]);

  // The blocks of a batch are next to each other, so they are read in one go.
  // Only the last block of a file can be short, and its entry covers it padded
  // out to the full block size with zeroes
  auto readbatch = [&](char *into, const u32 first, const u32 blocks)
  {
    const u64 offset = static_cast<u64>(first) * blocksize;
    const size_t span = static_cast<size_t>(blocks) * blocksize;
    const size_t length = (size_t)std::min(static_cast<u64>(span), filesize - offset);

    if (!diskfile->Read(offset, into, length))
      return false;

    filehasher.Update(offset, into, length);

    if (length < span)
      memset(&into[length], 0, span - length);

    return true;
  };

  // A verification entry is the 20 bytes a block is expected to hash to, so the
  // packet is handed to the hasher as it stands
  static_assert(sizeof(FILEVERIFICATIONENTRY) == 20, "a verification entry is a block hash");

  // A hasher belongs to one thread at a time, and the blocks of a batch go to
  // whichever of the pool's threads and the threads waiting on it take them, so
  // a block is checked with one taken for it and given back afterwards. There is
  // one for every thread which could be checking this file at once
  std::vector<std::unique_ptr<Hasher> > hashers;
  std::vector<Hasher*>                  idle;
  std::mutex                            idlemutex;

  for (u32 i = 0; i < blockpool->ThreadCount() + filethreads; ++i)
  {
    HasherConfig config;

    std::unique_ptr<Hasher> hasher = backends.hasher
      ? backends.hasher(config)
      : std::unique_ptr<Hasher>(new ReferenceHasher());

    if (!hasher || !hasher->Init(filesize, (size_t)blocksize, false))
      return false;

    idle.push_back(hasher.get());
    hashers.push_back(std::move(hasher));
  }

  struct Borrowed
  {
    Borrowed(std::vector<Hasher*> &idle, std::mutex &mutex)
    : idle(idle)
    , mutex(mutex)
    {
      std::lock_guard<std::mutex> lock(mutex);

      hasher = idle.back();
      idle.pop_back();
    }

    ~Borrowed(void)
    {
      std::lock_guard<std::mutex> lock(mutex);

      idle.push_back(hasher);
    }

    std::vector<Hasher*> &idle;
    std::mutex           &mutex;
    Hasher               *hasher;
  };

  // One block goes in a submission, because that is how the pool hands them
  // out. Filling the lanes of a hasher which takes several at once means having
  // it hand out a range of them instead
  auto checkblock = [&](const char *from, const u32 first, const u32 block)
  {
    const u64 length = std::min(blocksize, filesize - static_cast<u64>(block) * blocksize);
    const char *data = &from[static_cast<size_t>(block - first) * blocksize];

    char result = 0;

    {
      Borrowed borrowed(idle, idlemutex);

      borrowed.hasher->CheckBlocks(data, 1, 0, verificationpacket->VerificationEntry(block), &result);
    }

    if (!result)
      return;

    matched[block] = 1;

    progress.Add(length);
  };

  // What each batch which has been given to the pool is checking. The pool
  // takes its blocks one at a time, alongside the blocks of every other file
  // being scanned.
  struct Slot
  {
    decltype(&checkblock) check;
    BufferPool           *buffers;
    size_t                held;   // the buffer it read into
    u32                   first;

    void operator()(const size_t block) const
      {(*check)(buffers->At(held), first, (u32)block);}
  };

  std::vector<Slot> slot(slots);
  for (size_t s = 0; s < slots; ++s)
  {
    slot[s].check = &checkblock;
    slot[s].buffers = &scanbuffers;
  }

  bool readfailed = false;
  u32  nextblock = 0;

  size_t next = 0;         // the slot the next batch is given
  size_t oldest = 0;       // the slot of the batch which has been out longest
  size_t outstanding = 0;

  // Waits for the batch which has been with the pool longest, helping to check
  // it, and gives back the buffer it was reading from
  const std::function<void(void)> retire = [&]()
  {
    blockpool->Wait(batches[oldest]);
    scanbuffers.Give(slot[oldest].held);

    oldest = (oldest + 1) % slots;
    --outstanding;
  };

  // The pool has to be finished with every batch before the buffers and the
  // state the batches point at go away, whichever way the scan is left. This
  // is declared last so that it runs before any of them.
  struct Drain
  {
    const std::function<void(void)> *retire;
    const size_t                    *outstanding;

    ~Drain(void)
    {
      while (*outstanding > 0)
      {
        try
        {
          (*retire)();
        }
        catch (...)
        {
          // A batch which failed still has to be waited for, and the buffer
          // it was reading into still has to be given back
        }
      }
    }
  } drain{&retire, &outstanding};

  while (nextblock < blockcount)
  {
    if (IsCancelled())
      return false;

    // A file keeps to its share of the buffers while others are being read,
    // and takes back the oldest of its own rather than waiting on them
    const size_t share = std::max<size_t>(2, slots / std::max(1u, activereaders.load()));

    size_t buffer = 0;

    for (;;)
    {
      // Over its share, this file takes back one of its own before it may
      // read any further ahead
      if (outstanding >= share)
      {
        retire();
        continue;
      }

      if (scanbuffers.TryTake(buffer))
        break;

      // Every buffer is with another file. Waiting for this file's own oldest
      // batch keeps it from waiting on the files it is sharing them with,
      // which it has to do only when it has no batch of its own to take back
      if (0 == outstanding)
      {
        buffer = scanbuffers.Take();
        break;
      }

      retire();
    }

    const u32 blocks = std::min(batchblocks, blockcount - nextblock);

    slot[next].held = buffer;
    slot[next].first = nextblock;

    // The buffer is the pool's to give back only once the batch reading into
    // it has been submitted
    try
    {
      if (!readbatch(scanbuffers.At(buffer), nextblock, blocks))
      {
        scanbuffers.Give(buffer);
        readfailed = true;
        break;
      }

      blockpool->Submit(batches[next], nextblock, nextblock + blocks, slot[next]);
    }
    catch (...)
    {
      scanbuffers.Give(buffer);
      throw;
    }

    next = (next + 1) % slots;
    ++outstanding;
    nextblock += blocks;
  }

  while (outstanding > 0)
    retire();

  if (readfailed)
    return false;

  filehasher.GetHashes(filesize, hashfull, hash16k);

  for (u32 b=0; b<blockcount; ++b)
    if (matched[b])
      matchcount++;

  return true;
}

// Perform a sliding window scan of the DiskFile looking for blocks of data that
// might belong to any of the source files (for which a verification packet was
// available). If a block of data might be from more than one source file, prefer
// the one specified by the "sourcefile" parameter. If the first data block
// found is for a different source file then "sourcefile" is changed accordingly.
bool Par2Repairer::ScanDataFile(DiskFile                *diskfile,    // [in]
                                std::string             basepath,     // [in]
                                ProgressMeter<u64>      &progress,    // [in]
                                const bool              renameonly,   // [in]
                                Par2RepairerSourceFile* &sourcefile,  // [in/out]
                                MatchType               &matchtype,   // [out]
                                MD5Hash                 &hashfull,    // [out] only set if there are unverifiable source files
                                MD5Hash                 &hash16k,     // [out] only set if there are unverifiable source files
                                Par2FileResult          &result)      // [out]
{
  // How many blocks have been found
  u32 &count = result.blocksfound;

  // Is the file empty
  if (diskfile->FileSize() == 0)
  {
    matchtype = eNoMatch;
    count = 0;
    // The hash of an empty file is needed to match against source files
    // which have no verification packet.
    if (!unverifiablesourcefiles.empty())
    {
      hash16k = FinalMD5(*NewMD5Stream(backends));
      hashfull = hash16k;
    }

    result.scanned = true;

    return true;
  }

  // Assume we will make a perfect match for the file
  matchtype = eFullMatch;

  // How many matches have we had
  count = 0;

  // How many blocks have already been found
  u32 duplicatecount = 0;

  // Have we found data blocks in this file that belong to more than one target file
  bool multipletargets = false;

  // Total number of bytes that were skipped whilst scanning
  u64 skippeddata = 0;

  const u64 filesize = diskfile->FileSize();

  std::vector<char> alignedmatch;
  std::vector<char> searchable;
  u32 alignedcount = 0;
  const bool vouched = TakeKnownBlocks(diskfile, sourcefile, alignedmatch, searchable, alignedcount);
  const bool aligned = vouched
                       || ScanDataFileAligned(diskfile, progress, sourcefile,
                                              alignedmatch, alignedcount,
                                              hashfull, hash16k);

  // Blocks vouched for as present or missing are not read, and count as
  // scanned all the same
  if (vouched)
  {
    for (size_t block = 0; block < alignedmatch.size(); ++block)
    {
      if (alignedmatch[block] || !searchable[block])
        progress.Add(std::min(blocksize, filesize - (u64)block * blocksize));
    }
  }

  // Being told that none of the blocks are usable is an answer in itself, so
  // the file is not searched after all
  if (vouched && alignedcount == 0
      && std::find(searchable.begin(), searchable.end(), 1) == searchable.end())
  {
    matchtype = eNoMatch;
    count = 0;

    return true;
  }

  // The parts of the file which still have to be searched a byte at a time
  std::vector<std::pair<u64, u64> > searchranges;

  // Which blocks are where the set says they should be in this file
  std::vector<char> atownoffset;
  Par2RepairerSourceFile *const expectedfile = sourcefile;

  if (aligned && (alignedcount > 0 || vouched))
  {
    const u32 blockcount = (u32)alignedmatch.size();

    // Record the blocks which were found where they were expected. Their
    // lengths were set when the source file was given its data blocks.
    std::vector<DataBlock>::iterator sb = sourcefile->SourceBlocks();

    std::lock_guard<std::mutex> claim(blockClaimMutex);

    for (u32 blocknumber=0; blocknumber<blockcount; ++blocknumber)
    {
      if (alignedmatch[blocknumber])
      {
        if (blocksallocated)
          (*sb).SetLocation(diskfile, (u64)blocknumber * blocksize);

        count++;
      }

      ++sb;
    }

    if (alignedcount < blockcount)
    {
      matchtype = ePartialMatch;
      atownoffset = alignedmatch;

      // In rename-only mode, skip files that are not perfect matches
      if (renameonly)
        return true;

      // Search each run of blocks which was not where it was expected, other
      // than those the caller said are missing. The blocks on either side of a
      // run have been claimed already, so nothing outside these ranges is left
      // to find.
      for (u32 blocknumber=0; blocknumber<blockcount; )
      {
        if (alignedmatch[blocknumber] || (vouched && !searchable[blocknumber]))
        {
          ++blocknumber;
          continue;
        }

        const u32 gapfirst = blocknumber;
        while (blocknumber < blockcount && !alignedmatch[blocknumber]
               && !(vouched && !searchable[blocknumber]))
          ++blocknumber;

        searchranges.push_back(std::make_pair((u64)gapfirst * blocksize,
                                              std::min(filesize, (u64)blocknumber * blocksize)));
      }
    }
  }
  else
  {
    // Nothing is known about where the data is, so search all of it
    searchranges.push_back(std::make_pair((u64)0, filesize));
  }

  // Whichever scan read the whole of the file from its start produced the 16k
  // hash, and the whole file hash if that was asked for. Vouched blocks are
  // taken without reading anything
  bool filehashes = aligned && !vouched;

  if (!searchranges.empty())
  {

  const bool wholefilesearched = 1 == searchranges.size()
                                 && 0 == searchranges[0].first
                                 && filesize == searchranges[0].second;

  // The MD5 hash of the whole file is only needed to match against source
  // files which have no verification packet, and when it was asked for.
  const bool computefilehashes = ((fullhash && !filehashes) || !unverifiablesourcefiles.empty())
                                 && wholefilesearched;

  filehashes = filehashes || wholefilesearched;

  // Create the checksummer for the file
  FileCheckSummer filechecksummer(diskfile, blocksize, windowtable, backends, computefilehashes);

  // How far will we scan the file (1 byte at a time)
  // before skipping ahead looking for the next block
  u64 scandistance = std::min(skipleaway<<1, blocksize);

  // Distance to skip forward if we don't find a block
  u64 scanskip = skipdata ? blocksize - scandistance : 0;

  for (size_t range=0; range<searchranges.size(); ++range)
  {
  const u64 rangestart = searchranges[range].first;
  const u64 rangeend = searchranges[range].second;

  if (!filechecksummer.Start(rangestart))
    return false;

  // Which block do we expect to find first. Nothing is suggested at the start
  // of a range, just as nothing is suggested after a block is not found.
  const VerificationHashEntry *nextentry = 0;

  // Assume with are half way through scanning
  u64 scanoffset = scandistance >> 1;

  // Offset of last data that was found
  u64 lastmatchoffset = rangestart;

  u64 oldoffset = rangestart;
  u64 printprogress = 0;

  // Whilst we have not reached the end of the range
  while (filechecksummer.Offset() < rangeend)
  {
    if (IsCancelled())
      break;

    // Update progress indicator
    printprogress += filechecksummer.Offset() - oldoffset;
    if (printprogress >= blocksize || filechecksummer.ShortBlock())
    {
      progress.Add(printprogress);
      printprogress = 0;
    }
    oldoffset = filechecksummer.Offset();

    // If we fail to find a match, it might be because it was a duplicate of a block
    // that we have already found.
    bool duplicate;

    // Look for a match
    const VerificationHashEntry *currententry = verificationhashtable.FindMatch(nextentry, sourcefile, filechecksummer, duplicate);

    // A match is chosen again under the claim lock, so that two files cannot
    // both claim the same block
    std::unique_lock<std::mutex> claim(blockClaimMutex, std::defer_lock);
    if (currententry != 0 && blocksallocated)
    {
      claim.lock();
      currententry = verificationhashtable.FindMatch(nextentry, sourcefile, filechecksummer, duplicate);
      if (currententry == 0)
        claim.unlock();
    }

    // Did we find a match
    if (currententry != 0)
    {
      if (lastmatchoffset < filechecksummer.Offset() && observer && verbosity >= vbVerbose)
      {
        observer->OnDetail(vbVerbose, "No data found between offset " + std::to_string(lastmatchoffset)
                                    + " and " + std::to_string(filechecksummer.Offset()));
      }

      // Is this the first match
      if (count == 0)
      {
        // Which source file was it
        sourcefile = currententry->SourceFile();

        // If the first match found was not actually the first block
        // for the source file, or it was not at the start of the
        // data file: then this is a partial match.
        if (!currententry->FirstBlock() || filechecksummer.Offset() != 0)
        {
          matchtype = ePartialMatch;

          // In rename-only mode, skip files that are not perfect matches
          if (renameonly)
          {
            return true;
          }
        }
      }
      else
      {
        // If the match found is not the one which was expected
        // then this is a partial match

        if (currententry != nextentry)
        {
          matchtype = ePartialMatch;

          // In rename-only mode, skip files that are not perfect matches
          if (renameonly)
          {
            return true;
          }
        }

        // Is the match from a different source file
        if (sourcefile != currententry->SourceFile())
        {
          multipletargets = true;
        }
      }

      if (blocksallocated)
      {
        // Record the match
        currententry->SetBlock(diskfile, filechecksummer.Offset());
        claim.unlock();
      }

      // Update the number of matches found
      count++;

      if (!atownoffset.empty() && currententry->SourceFile() == expectedfile)
      {
        const size_t blocknumber = currententry->GetDataBlock() - &*expectedfile->SourceBlocks();
        if (blocknumber < atownoffset.size() && filechecksummer.Offset() == (u64)blocknumber * blocksize)
          atownoffset[blocknumber] = 1;
      }

      // What entry do we expect next
      nextentry = currententry->Next();

      // Advance to the next block
      if (!filechecksummer.Jump(currententry->GetDataBlock()->GetLength()))
        return false;

      // If the next match fails, assume we hare half way through scanning for the next block
      scanoffset = scandistance >> 1;

      // Update offset of last match
      lastmatchoffset = filechecksummer.Offset();
    }
    else
    {
      // This cannot be a perfect match
      matchtype = ePartialMatch;

      // In rename-only mode, skip files that are not perfect matches
      if (renameonly)
      {
        return true;
      }

      // Was this a duplicate match
      if (duplicate && false) // ignore duplicates
      {
        duplicatecount++;

        // What entry would we expect next
        nextentry = 0;

        // Advance one whole block
        if (!filechecksummer.Jump(blocksize))
          return false;
      }
      else
      {
        // What entry do we expect next
        nextentry = 0;

        if (!filechecksummer.Step())
          return false;

        u64 skipfrom = filechecksummer.Offset();

        // Have we scanned too far without finding a block?
        if (scanskip > 0
            && ++scanoffset >= scandistance
            && skipfrom < rangeend)
        {
          // Skip forwards to where we think we might find more data
          if (!filechecksummer.Jump(scanskip))
            return false;

          // Update the count of skipped data
          skippeddata += filechecksummer.Offset() - skipfrom;

          // Reset scan offset to 0
          scanoffset = 0;
        }

        // Step past offsets whose CRC no block has, up to a block from
        // oldoffset and short of the next skip
        if (scanskip == 0 || scanoffset + 1 < scandistance)
        {
          u64 limit = std::min(rangeend, oldoffset + blocksize);
          if (scanskip > 0)
            limit = std::min(limit, filechecksummer.Offset() + (scandistance - 1 - scanoffset));

          const u64 slidefrom = filechecksummer.Offset();
          if (!filechecksummer.StepWhileRuledOut(verificationhashtable.Filter(), limit))
            return false;

          if (scanskip > 0)
            scanoffset += filechecksummer.Offset() - slidefrom;
        }
      }
    }
  }

  if (filechecksummer.Offset() >= rangeend)
    progress.Add(filechecksummer.Offset() - oldoffset);

  if (lastmatchoffset < filechecksummer.Offset() && observer && verbosity >= vbVerbose)
  {
    observer->OnDetail(vbVerbose, "No data found between offset " + std::to_string(lastmatchoffset)
                                + " and " + std::to_string(filechecksummer.Offset()));
  }

  }

  // Get the Full and 16k hash values of the file
  if (wholefilesearched)
    filechecksummer.GetFileHashes(hashfull, hash16k);

  }

  if (observer && verbosity >= vbDebug)
  {
    std::ostringstream ss;
    if (duplicatecount > 0)
      ss << "[DEBUG] duplicates: " << duplicatecount << '\n';
    ss << "[DEBUG] matchcount: " << count << "\n"
      "[DEBUG] ----------------------";
    observer->OnDetail(vbDebug, ss.str());
  }

  // A search which found every block where it belongs leaves the file whole
  if (matchtype == ePartialMatch && !multipletargets && !atownoffset.empty()
      && std::find(atownoffset.begin(), atownoffset.end(), 0) == atownoffset.end())
  {
    matchtype = eFullMatch;
  }

  // Did we make any matches at all
  if (count > 0)
  {
    // If this still might be a perfect match, check the file size and number
    // of blocks to confirm. A full match verifies the file against the
    // verification packet, and the description packet's hashes are a
    // separate claim, so the 16k hash is checked as well, and the hash of
    // the whole file when that was asked for.
    if (matchtype            != eFullMatch ||
        count                != sourcefile->GetVerificationPacket()->BlockCount() ||
        diskfile->FileSize() != sourcefile->GetDescriptionPacket()->FileSize() ||
        (filehashes &&
         (hash16k != sourcefile->GetDescriptionPacket()->Hash16k() ||
          (fullhash &&
           hashfull != sourcefile->GetDescriptionPacket()->HashFull()))))
    {
      matchtype = ePartialMatch;
    }

    if (matchtype == eFullMatch && sourcefile->IsStored() && sourcefile->GetTargetFile() != diskfile)
      matchtype = ePartialMatch;
  }
  else
  {
    matchtype = eNoMatch;
  }

  result.scanned = true;
  result.complete = matchtype == eFullMatch;
  result.severalfiles = multipletargets;
  result.duplicateblocks = duplicatecount;
  result.skippedbytes = skippeddata;

  return true;
}

// Find out how much data we have found
void Par2Repairer::UpdateVerificationResults(void)
{
  availableblockcount = 0;
  missingblockcount = 0;

  completefilecount = 0;
  renamedfilecount = 0;
  damagedfilecount = 0;
  missingfilecount = 0;

  u32 filenumber = 0;
  std::vector<Par2RepairerSourceFile*>::iterator sf = sourcefiles.begin();

  // Check the recoverable files
  while (sf != sourcefiles.end() && filenumber < mainpacket->TotalFileCount())
  {
    Par2RepairerSourceFile *sourcefile = *sf;

    if (sourcefile)
    {
      // Was a perfect match for the file found
      if (sourcefile->GetCompleteFile() != 0)
      {
        // Is it the target file or a different one
        if (sourcefile->GetCompleteFile() == sourcefile->GetTargetFile())
        {
          completefilecount++;
        }
        else
        {
          renamedfilecount++;

          renamedlist[sourcefile->TargetFileName()] =
            sourcefile->GetCompleteFile()->FileName();
        }

        availableblockcount += sourcefile->BlockCount();
      }
      else
      {
        availableblockcount += sourcefile->BlocksFound();

        // Does the target file exist
        if (sourcefile->GetTargetExists())
        {
          damagedfilecount++;
        }
        else
        {
          missingfilecount++;
        }
      }
    }
    else
    {
      missingfilecount++;
    }

    ++filenumber;
    ++sf;
  }

  missingblockcount = sourceblockcount - availableblockcount;
}

// The bytes of the blocks a repair wrote into a file, and how many blocks
static u64 RewrittenBytes(const Par2RepairerSourceFile *sourcefile, const u64 blocksize, u32 *blocks = 0)
{
  const u64 filesize = sourcefile->GetDescriptionPacket()->FileSize();

  u64 total = 0;
  u32 count = 0;
  std::vector<DataBlock>::iterator tb = sourcefile->TargetBlocks();
  for (u32 blocknumber=0; blocknumber<sourcefile->BlockCount(); ++blocknumber, ++tb)
  {
    if (tb->IsSet())
    {
      total += std::min(blocksize, filesize - (u64)blocknumber * blocksize);
      count++;
    }
  }

  if (blocks)
    *blocks = count;

  return total;
}

// Tell the observer of each file the repair has written in full
void Par2Repairer::ReportWritten(void)
{
  if (0 == observer)
    return;

  for (auto *sourcefile : verifylist)
  {
    if (0 == sourcefile)
      continue;

    Par2FileResult result;
    result.filename = sourcefile->FileName();
    result.localfilename = sourcefile->TargetFileName();
    result.exists = true;
    result.filesize = sourcefile->GetDescriptionPacket()->FileSize();
    result.target = true;
    result.blocksfound = BlocksNeeded(sourcefile);
    result.blocksneeded = BlocksNeeded(sourcefile);
    u32 rewritten = 0;
    RewrittenBytes(sourcefile, blocksize, &rewritten);
    result.byteswritten = WrittenBytes(sourcefile->GetTargetFile());

    // A file repaired in place had only some of its blocks written
    if (0 != inplacefiles.count(sourcefile->GetTargetFile()))
    {
      result.inplace = true;
      result.blocksfound = rewritten;
    }

    observer->OnFile(phWriting, result.filename);
    observer->OnFileDone(phWriting, result);
  }
}

// The bytes the repair copied and the regions rebuilt into a file
u64 Par2Repairer::WrittenBytes(const DiskFile *targetfile) const
{
  auto written = [targetfile](const DataBlock *block) {
    return 0 != block && block->IsSet() && block->GetDiskFile() == targetfile;
  };

  u64 total = 0;
  for (const DataBlock *block : copyblocks)
  {
    if (written(block))
      total += block->GetLength();
  }

  for (const RepairRegion &region : regions)
  {
    for (const DataBlock *block : region.outputblocks)
    {
      if (written(block) && block->GetLength() > region.offset)
        total += std::min(region.length, block->GetLength() - region.offset);
    }
  }

  return total;
}

// Whether a block of a file was found in its target file at its own offset
static bool AtOwnOffset(const DataBlock &block, const DiskFile *targetfile, const u32 blocknumber, const u64 blocksize)
{
  return block.IsSet() && block.GetDiskFile() == targetfile && block.GetOffset() == (u64)blocknumber * blocksize;
}

// Each damaged file of the set a repair could write into, and why it cannot be
// repaired in place, empty where it can: every stored file, and disk files when
// inplacerepair is set
std::vector<Par2Repairer::InPlaceCandidate> Par2Repairer::InPlaceCandidates(void) const
{
  std::vector<InPlaceCandidate> candidates;

  if (!blocksallocated)
    return candidates;

  const u32 recoverable = mainpacket->RecoverableFileCount();

  // Files holding data the repair reads, other than their own blocks at their
  // own offsets, and files which are a complete copy of a file
  std::set<DiskFile*> mustpreserve;
  std::set<DiskFile*> completefiles;

  for (const auto &rp : recoverypacketmap)
  {
    if (rp.second->GetDataBlock()->IsSet())
      mustpreserve.insert(rp.second->GetDataBlock()->GetDiskFile());
  }

  for (u32 filenumber=0; filenumber<sourcefiles.size(); ++filenumber)
  {
    Par2RepairerSourceFile *sourcefile = sourcefiles[filenumber];
    if (sourcefile == 0)
      continue;

    if (sourcefile->GetCompleteFile() != 0)
      completefiles.insert(sourcefile->GetCompleteFile());

    if (filenumber >= recoverable)
      continue;

    std::vector<DataBlock>::iterator sb = sourcefile->SourceBlocks();
    for (u32 blocknumber=0; blocknumber<sourcefile->BlockCount(); ++blocknumber, ++sb)
    {
      if (sb->IsSet() && !AtOwnOffset(*sb, sourcefile->GetTargetFile(), blocknumber, blocksize))
        mustpreserve.insert(sb->GetDiskFile());
    }
  }

  for (u32 filenumber=0; filenumber<recoverable && filenumber<sourcefiles.size(); ++filenumber)
  {
    Par2RepairerSourceFile *sourcefile = sourcefiles[filenumber];
    if (sourcefile == 0
        || !sourcefile->GetTargetExists()
        || sourcefile->GetTargetFile() == sourcefile->GetCompleteFile()
        || (!inplacerepair && !sourcefile->IsStored()))
      continue;

    DiskFile *targetfile = sourcefile->GetTargetFile();
    const u64 filesize = sourcefile->GetDescriptionPacket()->FileSize();

    u32 blockstowrite = 0;
    std::vector<DataBlock>::iterator sb = sourcefile->SourceBlocks();
    for (u32 blocknumber=0; blocknumber<sourcefile->BlockCount(); ++blocknumber, ++sb)
    {
      if (!AtOwnOffset(*sb, targetfile, blocknumber, blocksize))
        blockstowrite++;
    }

    std::string reason;
    if (skipdata)
      reason = "data skipping may have missed some of its blocks";
    else if (targetfile->FileSize() != filesize)
      reason = "its size differs from the original";
    else if (sourcefile->GetCompleteFile() != 0)
      reason = "an undamaged copy of it exists under another name";
    else if (completefiles.count(targetfile) != 0)
      reason = "it is an undamaged copy of another file";
    else if (mustpreserve.count(targetfile) != 0)
      reason = "it holds data that is needed to repair a file";
    else if (blockstowrite == 0)
      reason = "its blocks are intact but the file as a whole does not match";
    else if (blockstowrite == sourcefile->BlockCount() && !HasDamagedRange(sourcefile) && !sourcefile->IsStored())
      reason = "none of its blocks were found in it";

    candidates.push_back(InPlaceCandidate{sourcefile, reason});
  }

  return candidates;
}

// Open for update each damaged file which holds no data but its own blocks at
// their own offsets, with target blocks for only the blocks it is missing.
// False, which is recorded, when a stored file cannot be repaired in place.
bool Par2Repairer::OpenInPlaceTargetFiles(void)
{
  const std::vector<InPlaceCandidate> candidates = InPlaceCandidates();

  for (const auto &candidate : candidates)
  {
    if (candidate.refusal.empty() || !candidate.sourcefile->IsStored())
      continue;

    errorlog.Record(ecNotRepairableInPlace,
                    "Cannot repair " + candidate.sourcefile->FileName() + " in place because " + candidate.refusal,
                    candidate.sourcefile->GetTargetFile()->FileName());
    return false;
  }

  for (const auto &candidate : candidates)
  {
    Par2RepairerSourceFile *sourcefile = candidate.sourcefile;
    DiskFile *targetfile = sourcefile->GetTargetFile();
    const u64 filesize = sourcefile->GetDescriptionPacket()->FileSize();

    std::string reason = candidate.refusal;
    std::string openfailure;
    if (reason.empty() && !targetfile->OpenForUpdate(&openfailure))
      reason = "it could not be opened for writing: " + openfailure;

    std::string path;
    std::string name;
    DiskFile::SplitFilename(targetfile->FileName(), path, name);

    if (!reason.empty())
    {
      errorlog.Warn(wcNotRepairedInPlace,
                    "Cannot repair \"" + name + "\" in place because "
                    + reason + ".  A new copy will be written.",
                    targetfile->FileName());
      continue;
    }

    std::vector<DataBlock>::iterator sb = sourcefile->SourceBlocks();
    std::vector<DataBlock>::iterator tb = sourcefile->TargetBlocks();
    for (u32 blocknumber=0; blocknumber<sourcefile->BlockCount(); ++blocknumber, ++sb, ++tb)
    {
      if (AtOwnOffset(*sb, targetfile, blocknumber, blocksize))
        continue;

      const u64 offset = (u64)blocknumber * blocksize;
      tb->SetLocation(targetfile, offset);
      tb->SetLength(std::min(blocksize, filesize-offset));
    }

    inplacefiles.insert(targetfile);
    verifylist.push_back(sourcefile);
  }

  return true;
}

// Rename any damaged or missnamed target files.
bool Par2Repairer::RenameTargetFiles(const std::string &basepath)
{
  u32 filenumber = 0;
  std::vector<Par2RepairerSourceFile*>::iterator sf = sourcefiles.begin();

  // Rename any damaged target files
  while (sf != sourcefiles.end() && filenumber < mainpacket->TotalFileCount())
  {
    Par2RepairerSourceFile *sourcefile = *sf;
    if (sourcefile)
    {
      // If the target file exists but is not a complete version of the file
      if (sourcefile->GetTargetExists() &&
          !sourcefile->IsStored() &&
          sourcefile->GetTargetFile() != sourcefile->GetCompleteFile() &&
          0 == inplacefiles.count(sourcefile->GetTargetFile()))
      {
        DiskFile *targetfile = sourcefile->GetTargetFile();

        // Rename it
        diskFileMap.Remove(targetfile);

        const std::string original = targetfile->FileName();
        const bool renamed = targetfile->Rename();

        bool success = diskFileMap.Insert(targetfile);
        assert(success);
        (void)success;

        if (!renamed)
          return false;

        backuplist.push_back(targetfile);
        backupnames[targetfile] = original;

        // We no longer have a target file
        sourcefile->SetTargetExists(false);
        sourcefile->SetTargetFile(0);
      }
    }

    ++sf;
    ++filenumber;
  }

  // Rename any damaged copy found under another name the set gives a file,
  // which the repair would otherwise leave beside the one it rebuilds
  for (const auto &other : othernamedfiles)
  {
    DiskFile *copy = diskFileMap.Find(other.first);
    if (copy == 0)
      continue;

    // A complete copy is renamed into place instead
    const bool complete = std::any_of(sourcefiles.begin(), sourcefiles.end(),
                                      [copy](const Par2RepairerSourceFile *sf) { return sf && sf->GetCompleteFile() == copy; });

    // A file holding none of the blocks is not a copy at all
    const Par2RepairerSourceFile *sourcefile = other.second;
    std::vector<DataBlock>::iterator block = sourcefile->SourceBlocks();
    bool holdsblocks = false;
    for (u32 i = 0; i < sourcefile->BlockCount() && !holdsblocks; i++, ++block)
      holdsblocks = (block->GetDiskFile() == copy);

    if (complete || !holdsblocks)
      continue;

    diskFileMap.Remove(copy);

    const std::string original = copy->FileName();
    const bool renamed = copy->Rename();

    bool success = diskFileMap.Insert(copy);
    assert(success);
    (void)success;

    if (!renamed)
      return false;

    backuplist.push_back(copy);
    backupnames[copy] = original;
  }

  filenumber = 0;
  sf = sourcefiles.begin();

  // Rename any missnamed but complete versions of the files
  while (sf != sourcefiles.end() && filenumber < mainpacket->TotalFileCount())
  {
    Par2RepairerSourceFile *sourcefile = *sf;
    if (sourcefile)
    {
      // If there is no targetfile and there is a complete version. One outside
      // the base path is copied into place instead.
      if (sourcefile->GetTargetFile() == 0 &&
          !sourcefile->IsStored() &&
          sourcefile->GetCompleteFile() != 0 &&
          0 == sourcefile->GetCompleteFile()->FileName().compare(0, basepath.length(), basepath))
      {
        DiskFile *targetfile = sourcefile->GetCompleteFile();
        const std::string targetname = sourcefile->TargetFileName();

        // A directory which is a link would put the file outside the basepath
        if (DiskFile::HasLinkedDirectory(basepath, targetname))
        {
          errorlog.Record(ecFileRenameFailed, "A directory on the way to it is a link", targetname);
          return false;
        }

        // Rename it
        diskFileMap.Remove(targetfile);

        std::string reason;
        const bool renamed = targetfile->Rename(targetname, reason);

        bool success = diskFileMap.Insert(targetfile);
        assert(success);
        (void)success;

        // A copy which cannot be renamed into place is copied there instead
        if (!renamed)
        {
          errorlog.Warn(wcRenameFailed,
                        "Could not rename \"" + targetfile->FileName() + "\" into place, so it will be copied.",
                        targetfile->FileName(),
                        "       " + reason + "\n");

          ++sf;
          ++filenumber;
          continue;
        }

        // A backup renamed into place is no longer a backup
        std::vector<DiskFile*>::iterator backup = std::find(backuplist.begin(), backuplist.end(), targetfile);
        if (backup != backuplist.end())
        {
          backuplist.erase(backup);
          backupnames.erase(targetfile);
        }

        // This file is now the target file
        sourcefile->SetTargetExists(true);
        sourcefile->SetTargetFile(targetfile);

        // We have one more complete file, and one fewer with the wrong name
        completefilecount++;
        if (renamedfilecount > 0)
          renamedfilecount--;
      }
    }

    ++sf;
    ++filenumber;
  }

  return true;
}

// Create a missing stored file through the storage
DiskFile *Par2Repairer::CreateStoredFile(Par2RepairerSourceFile *sourcefile)
{
  const std::string name = sourcefile->FileName();

  std::string reason;
  std::unique_ptr<StorageFile> file = backends.storage->Create(name, sourcefile->GetDescriptionPacket()->FileSize(), reason);
  if (!file)
  {
    errorlog.Record(ecFileCreateFailed, "Could not create " + name + ": " + reason, sourcefile->TargetFileName());
    return 0;
  }

  return StoredDiskFile(sourcefile, std::move(file));
}

// Create a missing file on disk under the base path
DiskFile *Par2Repairer::CreateDiskFile(const std::string &filename, const u64 filesize)
{
  // A directory which is a link would put the file outside the basepath
  if (DiskFile::HasLinkedDirectory(basepath, filename))
  {
    errorlog.Record(ecFileCreateFailed, "A directory on the way to it is a link", filename);
    return 0;
  }

  // A file which already exists but was never scanned is not written over
  if (DiskFile::FileExists(filename))
  {
    errorlog.Record(ecNotVerified, "The file already exists but was not scanned", filename);
    return 0;
  }

  auto *targetfile = new DiskFile(&errorlog);
  if (!targetfile->Create(filename, filesize))
  {
    delete targetfile;
    return 0;
  }

  return targetfile;
}

// Work out which files are being repaired, create them, and allocate
// target DataBlocks to them, and remember them for later verification.
bool Par2Repairer::CreateTargetFiles(void)
{
  u32 filenumber = 0;
  std::vector<Par2RepairerSourceFile*>::iterator sf = sourcefiles.begin();

  // Create any missing target files
  while (sf != sourcefiles.end() && filenumber < mainpacket->TotalFileCount())
  {
    Par2RepairerSourceFile *sourcefile = *sf;
    if (sourcefile)
    {
      // If the file does not exist
      if (!sourcefile->GetTargetExists())
      {
        std::string filename = sourcefile->TargetFileName();
        u64 filesize = sourcefile->GetDescriptionPacket()->FileSize();

        DiskFile *targetfile = sourcefile->IsStored()
                               ? CreateStoredFile(sourcefile)
                               : CreateDiskFile(filename, filesize);
        if (0 == targetfile)
          return false;

        // This file is now the target file
        sourcefile->SetTargetExists(true);
        sourcefile->SetTargetFile(targetfile);

        // Remember this file
        bool success = diskFileMap.Insert(targetfile);
        assert(success);
        (void)success;

        u64 offset = 0;
        std::vector<DataBlock>::iterator tb = sourcefile->TargetBlocks();

        // Allocate all of the target data blocks
        while (offset < filesize)
        {
          DataBlock &datablock = *tb;

          datablock.SetLocation(targetfile, offset);
          datablock.SetLength(std::min(blocksize, filesize-offset));

          offset += blocksize;
          ++tb;
        }

        // Add the file to the list of those that will need to be verified
        // once the repair has completed.
        verifylist.push_back(sourcefile);
      }
    }

    ++sf;
    ++filenumber;
  }

  return true;
}

// Cut the blocks into regions, by the ranges of the files among inplace
std::vector<DamageRegion> Par2Repairer::DamagedRegionsFor(const std::set<DiskFile*> &inplace) const
{
  std::vector<bool> found;
  found.reserve(sourceblockcount);
  for (const DataBlock &sourceblock : sourceblocks)
    found.push_back(sourceblock.IsSet());

  // Only a file repaired in place is written no more than its ranges
  std::vector<DamagedFile> files;
  for (const Par2RepairerSourceFile *sourcefile : sourcefiles)
  {
    if (0 == sourcefile || 0 == inplace.count(sourcefile->GetTargetFile()))
      continue;

    auto dr = damagedranges.find(sourcefile->FileName());
    if (dr == damagedranges.end())
      continue;

    DamagedFile file;
    file.firstblock = sourcefile->FirstBlockNumber();
    file.filesize = sourcefile->GetDescriptionPacket()->FileSize();
    file.ranges = dr->second;
    files.push_back(std::move(file));
  }

  return PlanDamagedRegions(blocksize, found, files);
}

// The recovery blocks a repair needs: the most blocks erased in any one region
// of the files a repair in place would write into
u32 Par2Repairer::RecoveryBlocksNeeded(void) const
{
  const bool anystored = std::any_of(sourcefiles.begin(), sourcefiles.end(),
                                     [](const Par2RepairerSourceFile *sf) { return sf && sf->IsStored(); });
  if (damagedranges.empty() || (!inplacerepair && !anystored) || !blocksallocated)
    return missingblockcount;

  std::set<DiskFile*> inplace;
  for (const auto &candidate : InPlaceCandidates())
  {
    if (candidate.refusal.empty())
      inplace.insert(candidate.sourcefile->GetTargetFile());
  }

  u32 needed = 0;
  for (const DamageRegion &region : DamagedRegionsFor(inplace))
    needed = std::max(needed, (u32)std::count(region.present.begin(), region.present.end(), false));

  return needed;
}

// Divide the blocks into the regions a repair works through, and work out
// where each block is read from, which blocks are copied directly to the
// output, and which each region rebuilds.
void Par2Repairer::PlanRegions(void)
{
  regions.clear();
  readblocks.assign(sourceblockcount, 0);
  copyblocks.assign(sourceblockcount, 0);

  std::vector<DamageRegion> planned = MergeDamagedRegions(DamagedRegionsFor(inplacefiles),
                                                         (u32)recoverypacketmap.size(),
                                                         MAX_REPAIR_REGIONS);

  for (u32 index = 0; index < sourceblockcount; index++)
  {
    if (sourceblocks[index].IsSet())
    {
      // The block is read as input, and might also need to be copied
      readblocks[index] = &sourceblocks[index];
      copyblocks[index] = &targetblocks[index];
    }
  }

  for (DamageRegion &damage : planned)
  {
    RepairRegion region;
    region.offset = damage.offset;
    region.length = damage.length;
    region.present = std::move(damage.present);

    for (u32 index = 0; index < sourceblockcount; index++)
    {
      if (!region.present[index])
      {
        region.outputblocks.push_back(&targetblocks[index]);
      }
      else if (!sourceblocks[index].IsSet())
      {
        // Damaged elsewhere, the block is read where it is being repaired
        assert(targetblocks[index].IsSet());
        readblocks[index] = &targetblocks[index];
      }
    }

    regions.push_back(std::move(region));
  }
}

// Solve the Reed Solomon matrix for a region, and note the recovery blocks it
// reads.
Result Par2Repairer::SolveRegion(RepairRegion &region, Processor *offeredto)
{
  std::vector<u16> available;
  for (const auto &rp : recoverypacketmap)
    available.push_back((u16)rp.first);

  const Result solved = erasuresolutions.Solve(region.present, available, offeredto,
                                               observer, verbosity, errorlog, region.solution);
  if (solved != eSuccess)
    return solved;

  region.ownfactors = region.solution->ownfactors;
  region.recoveryblocks.clear();

  for (u16 exponent : region.solution->exponents)
  {
    auto rp = recoverypacketmap.find(exponent);
    if (rp == recoverypacketmap.end())
    {
      errorlog.Record(ecInternalError, "The Reed Solomon matrix used a recovery block which was not loaded");
      return eLogicError;
    }

    region.recoveryblocks.push_back(rp->second->GetDataBlock());
  }

  return eSuccess;
}

// The files being read take the buffers they read into from these, which
// between them hold two batches for each of the filecount files which may be
// read at once. A batch is a whole number of blocks: SCAN_BATCH_PER_THREAD of
// them for every thread which will check it, fewer where the buffers would
// take more than the memory limit between them, and never fewer than one each.
// The buffers are given up before a repair allocates the ones it works
// through, so the two never hold that memory at the same time.
void Par2Repairer::ResetScanBuffers(const size_t filecount, const u64 filesize)
{
  // The blocks of a file are only checked where they are expected to be when
  // there are verification packets to check them against and more than one
  // thread to do it with, so otherwise nothing would ever be read into them
  if (!blockverifiable || 0 == CheckingPool())
  {
    scanbuffers.Reset(0, 0);
    return;
  }

  const u32 readers = FileThreads(filecount);
  const u32 workers = std::max(1u, totalthreads / readers);

  size_t affordable = std::max<size_t>(1, scanmemorylimit / (2 * readers) / (size_t)blocksize);

  // A file needs no more than its own blocks
  if (filesize > 0)
    affordable = std::min<size_t>(affordable, (size_t)((filesize + blocksize - 1) / blocksize));

  const u32 blocksperbatch = (u32)std::min<size_t>((size_t)workers * SCAN_BATCH_PER_THREAD, affordable);

  scanbuffers.Reset(2 * readers, (size_t)blocksperbatch * (size_t)blocksize);
}

// Every file being read shares these threads to check its blocks and packets with
TaskPool* Par2Repairer::CheckingPool(void)
{
  if (totalthreads < 2)
    return 0;

  if (!blockpool)
    blockpool.reset(new TaskPool(totalthreads));

  return blockpool->ThreadCount() >= 2 ? blockpool.get() : 0;
}

// Allocate memory buffers for reading and writing data to disk.
bool Par2Repairer::AllocateBuffers(size_t memorylimit)
{
  // The output the processors of every region hold together, for chunks of a
  // given size
  const auto held = [this](u64 size)
  {
    u64 bytes = 0;
    for (const RepairRegion &region : regions)
      bytes += region.outputblocks.size() * std::min(size, region.length);
    return bytes;
  };

  // The largest chunk, in whole words, whose output fits the memory limit
  u64 low = 1;
  u64 high = std::max<u64>(1, blocksize / 4);
  while (low < high)
  {
    const u64 middle = low + (high - low + 1) / 2;
    if (held(middle * 4) <= memorylimit)
      low = middle;
    else
      high = middle - 1;
  }
  chunksize = held(blocksize) <= memorylimit ? blocksize : low * 4;

  if (MAX_CHUNK_SIZE != 0 && chunksize > MAX_CHUNK_SIZE)
    chunksize = MAX_CHUNK_SIZE;

  // Allocate the two buffers
  transferbuffer = AllocateBytes((size_t)chunksize * NUM_TRANSFER_BUFFERS);
  outputbuffer = AllocateBytes((size_t)chunksize);

  if (observer && verbosity >= vbDebug)
    observer->OnDetail(vbDebug, "[DEBUG] Process chunk size: " + std::to_string(chunksize));

  if (transferbuffer == NULL || outputbuffer == NULL)
  {
    errorlog.Record(ecOutOfMemory, "Could not allocate the transfer buffers");
    return false;
  }

  return true;
}

// The threads each region's processor works with: one for each region which
// rebuilds blocks, and those left over shared among them by the bytes each
// rebuilds, the largest remainders first
std::vector<u32> Par2Repairer::ThreadShares(void) const
{
  const u32 threads = std::max(1u, totalthreads);
  std::vector<u32> shares(regions.size(), 0);

  u64 work = 0;
  u32 rebuilding = 0;
  for (const RepairRegion &region : regions)
  {
    work += region.length * region.outputblocks.size();
    rebuilding += region.outputblocks.empty() ? 0 : 1;
  }

  if (rebuilding == 0 || rebuilding >= threads)
  {
    for (size_t index = 0; index < regions.size(); index++)
      shares[index] = regions[index].outputblocks.empty() ? 0 : 1;
    return shares;
  }

  const u32 spare = threads - rebuilding;
  u32 given = 0;
  std::vector<std::pair<u64, size_t> > remainders;
  for (size_t index = 0; index < regions.size(); index++)
  {
    const RepairRegion &region = regions[index];
    if (region.outputblocks.empty())
      continue;

    const u64 scaled = spare * region.length * region.outputblocks.size();
    shares[index] = 1 + (u32)(scaled / work);
    given += (u32)(scaled / work);
    remainders.push_back(std::make_pair(scaled % work, index));
  }

  std::stable_sort(remainders.begin(), remainders.end(),
            [](const std::pair<u64, size_t> &a, const std::pair<u64, size_t> &b) {return a.first > b.first;});
  for (size_t next = 0; given < spare; next++, given++)
    shares[remainders[next].second]++;

  return shares;
}

// Build the processor for a region, with threads to work with, for chunks of
// the size AllocateBuffers chose cut to the region
bool Par2Repairer::BuildProcessor(size_t memorylimit, RepairRegion &region, u32 threads)
{
  erasuresolutions.ForgetOffers();

  ProcessorConfig config;
  config.numthreads = threads;
  config.memorylimit = memorylimit;

  region.processor = backends.processor
    ? backends.processor(config)
    : std::unique_ptr<Processor>(new ReferenceProcessor(rs, threads));

  if (!region.processor)
  {
    errorlog.Record(ecProcessorFailed, "The processor the application supplied built nothing");
    return false;
  }

  if (!region.processor->Init((size_t)std::min((u64)chunksize, region.length), (u32)region.outputblocks.size()))
  {
    errorlog.Record(ecOutOfMemory, "The processor could not allocate its buffers");
    return false;
  }

  return true;
}

// Read the chunk of every block once, process the part of it each region
// covers through that region's matrix, and write what is rebuilt to disk.
bool Par2Repairer::ProcessData(u64 blockoffset, size_t blocklength, ProgressMeter<u64> &progress)
{
  // A region which rebuilds blocks in this chunk, and how far it has got
  struct Active
  {
    RepairRegion     *region;
    size_t            skip;        // Where it starts in the chunk
    size_t            length;      // How much of the chunk it covers
    u32               inputindex;  // Its next submission
    std::vector<u16>  factors;     // A matrix column for each transfer buffer
  };

  std::vector<Active> active;
  for (RepairRegion &region : regions)
  {
    const u64 from = std::max(blockoffset, region.offset);
    const u64 to = std::min(blockoffset + blocklength, region.offset + region.length);
    if (from >= to || region.outputblocks.empty())
      continue;

    Active part;
    part.region = &region;
    part.skip = (size_t)(from - blockoffset);
    part.length = (size_t)(to - from);
    part.inputindex = 0;
    part.factors.resize(region.ownfactors ? 0 : region.outputblocks.size() * NUM_TRANSFER_BUFFERS);

    region.processor->SetChunkLength(part.length);
    region.processor->ResetOutput();

    active.push_back(std::move(part));
  }

  DiskFile *lastopenfile = NULL;
  bool failed = false;

  // Whether a cancel stopped the work before the whole chunk was read
  bool stopped = false;

  // Whether the last file was opened here, rather than for update beforehand
  bool lastopenedbyus = false;

  // Every buffer starts free, and comes free again once each region given it
  // has finished with it
  std::vector<std::shared_future<void> > bufferfree[NUM_TRANSFER_BUFFERS];
  u32 bufferindex = 0;

  // With more regions than threads, no more submissions are multiplied at once
  // than there are threads, the oldest finishing before another is made
  const size_t inflightlimit = active.size() > std::max(1u, totalthreads) ? std::max(1u, totalthreads) : 0;
  std::deque<std::shared_future<void> > inflight;

  // Read length bytes from offset in block into the next free buffer
  auto read = [&](DataBlock *block, u64 offset, size_t length) -> void* {
    if (IsCancelled())
    {
      stopped = true;
      return 0;
    }

    // Are we reading from a new file?
    if (lastopenfile != block->GetDiskFile())
    {
      // Close the last file
      if (lastopenfile != NULL && lastopenedbyus)
      {
        lastopenfile->Close();
      }

      // Open the new file
      lastopenfile = block->GetDiskFile();
      lastopenedbyus = !lastopenfile->IsOpen();
      if (lastopenedbyus && !lastopenfile->Open())
      {
        errorlog.RecordIfNone(ecFileOpenFailed, "Could not reopen the file to read from",
                              lastopenfile->FileName());
        failed = true;
        return 0;
      }
    }

    // Wait for the next input buffer to come free
    void *inputbuffer = &((u8*)transferbuffer)[(size_t)chunksize * bufferindex];
    for (std::shared_future<void> &free : bufferfree[bufferindex])
      free.get();
    bufferfree[bufferindex].clear();

    if (!block->ReadData(offset, length, inputbuffer))
    {
      failed = true;
      return 0;
    }

    return inputbuffer;
  };

  // Process data against every output block of a region
  auto submit = [&](Active &part, const void *data) {
    const RepairRegion &region = *part.region;
    const u32 outputcount = (u32)region.outputblocks.size();

    // Look up the matrix column, unless the processor has its own
    u16 *column = region.ownfactors ? NULL : &part.factors[(size_t)bufferindex * outputcount];
    if (!region.ownfactors)
    {
      for (u32 outputindex=0; outputindex<outputcount; outputindex++)
        column[outputindex] = region.solution->rs.GetFactor(part.inputindex, outputindex);
    }

    for (; inflightlimit != 0 && inflight.size() >= inflightlimit; inflight.pop_front())
      inflight.front().wait();

    region.processor->WaitForAdd();
    std::shared_future<void> processed = region.processor->AddInput(data, part.length, part.inputindex, column).share();
    bufferfree[bufferindex].push_back(processed);
    if (inflightlimit != 0)
      inflight.push_back(processed);
    part.inputindex++;
  };

  // For each source block, read once for every region it is present in
  for (u32 index = 0; index < sourceblockcount && !failed && !stopped; index++)
  {
    DataBlock *copyblock = copyblocks[index];
    const bool copies = 0 != copyblock && copyblock->IsSet();
    const bool used = std::any_of(active.begin(), active.end(),
                                  [index](const Active &part) {return part.region->present[index];});
    if (0 == readblocks[index])
      continue;

    if (!copies && !used)
    {
      progress.Add(blocklength);
      continue;
    }

    void *inputbuffer = read(readblocks[index], blockoffset, blocklength);
    if (0 == inputbuffer)
      break;

    // Does this block need to be copied to the target file
    size_t wrote;
    if (copies && !copyblock->WriteData(blockoffset, blocklength, inputbuffer, wrote))
    {
      failed = true;
      break;
    }

    for (Active &part : active)
    {
      if (part.region->present[index])
        submit(part, (const u8*)inputbuffer + part.skip);
    }

    bufferindex = (bufferindex + 1) % NUM_TRANSFER_BUFFERS;

    progress.Add(blocklength);
  }

  // Then the recovery blocks each region uses, over its own part of the chunk
  for (Active &part : active)
  {
    for (DataBlock *recoveryblock : part.region->recoveryblocks)
    {
      if (failed || stopped)
        break;

      void *inputbuffer = read(recoveryblock, blockoffset + part.skip, part.length);
      if (0 == inputbuffer)
        break;

      submit(part, inputbuffer);
      bufferindex = (bufferindex + 1) % NUM_TRANSFER_BUFFERS;

      progress.Add(part.length);
    }
  }

  for (Active &part : active)
    part.region->processor->EndInput();

  // Close the last file
  if (lastopenfile != NULL && lastopenedbyus)
  {
    lastopenfile->Close();
  }

  if (failed || stopped)
    return false;

  // For each output block that has been recomputed
  for (Active &part : active)
  {
    Processor &processor = *part.region->processor;
    const u64 offset = blockoffset + part.skip;

    for (u32 outputindex=0; outputindex<part.region->outputblocks.size(); outputindex++)
    {
      // Take the accumulated output block from the processor
      const void *outbuf = processor.PeekOutput(outputindex);
      if (outbuf == NULL)
      {
        if (!processor.GetOutput(outputindex, outputbuffer))
        {
          errorlog.Record(ecProcessorFailed, "The processor could not return the rebuilt data");
          return false;
        }
        outbuf = outputbuffer;
      }

      // Write the data to the target file
      size_t wrote;
      if (!part.region->outputblocks[outputindex]->WriteData(offset, part.length, outbuf, wrote))
        return false;
    }
  }

  return true;
}

// Whether a file repaired in place is verified by reading back only the blocks
// the repair wrote, which is when no blocks were vouched for and those blocks
// are no more work for one thread than the whole file is for all of them
bool Par2Repairer::VerifiesInPlace(const Par2RepairerSourceFile *sourcefile) const
{
  DiskFile *targetfile = sourcefile->GetTargetFile();
  if (fullhash || anyvouched || 0 == targetfile || 0 == inplacefiles.count(targetfile))
    return false;

  u32 rewritten = 0;
  RewrittenBytes(sourcefile, blocksize, &rewritten);
  return (u64)rewritten * std::max(1u, totalthreads) <= sourcefile->BlockCount();
}

// Check the blocks an in-place repair wrote against the verification packet,
// and the first 16k of the file against the description packet
bool Par2Repairer::VerifyInPlaceFile(Par2RepairerSourceFile *sourcefile, ProgressMeter<u64> &progress)
{
  DiskFile *targetfile = sourcefile->GetTargetFile();
  const VerificationPacket *verificationpacket = sourcefile->GetVerificationPacket();
  const u64 filesize = sourcefile->GetDescriptionPacket()->FileSize();

  if (observer)
    observer->OnFile(progress.GetPhase(), sourcefile->FileName());

  Par2FileResult result;
  result.filename = sourcefile->FileName();
  result.localfilename = targetfile->FileName();
  result.exists = true;
  result.filesize = targetfile->FileSize();
  result.target = true;

  if (targetfile->IsOpen())
    targetfile->Close();

  sourcefile->SetCompleteFile(0);

  if (!targetfile->Open())
    return false;

  std::unique_ptr<Hasher> hasher(backends.hasher ? backends.hasher(HasherConfig()) : nullptr);
  if (!hasher || !hasher->Init(filesize, (size_t)blocksize, false))
  {
    hasher.reset(new ReferenceHasher());
    hasher->Init(filesize, (size_t)blocksize, false);
  }

  // A buffer the scan reads into, which the memory limit sized, when there is
  // one large enough
  struct Borrowed
  {
    BufferPool *pool;
    size_t      index;
    ~Borrowed(void) {if (pool) pool->Give(index);}
  } borrowed{0, 0};

  std::vector<char> own;
  char *buffer;
  if (scanbuffers.Count() > 0 && scanbuffers.Size() >= blocksize)
  {
    borrowed.index = scanbuffers.Take();
    borrowed.pool = &scanbuffers;
    buffer = scanbuffers.At(borrowed.index);
  }
  else
  {
    own.resize((size_t)blocksize);
    buffer = own.data();
  }

  bool intact = true;

  std::vector<DataBlock>::iterator sb = sourcefile->SourceBlocks();
  std::vector<DataBlock>::iterator tb = sourcefile->TargetBlocks();

  for (u32 blocknumber=0; blocknumber<sourcefile->BlockCount(); ++blocknumber, ++sb, ++tb)
  {
    if (!tb->IsSet())
    {
      if (sb->IsSet())
        result.blocksfound++;
      continue;
    }

    if (IsCancelled())
    {
      targetfile->Close();
      return false;
    }

    // The last block is hashed padded out to the full block size with zeroes
    const u64 offset = (u64)blocknumber * blocksize;
    const size_t length = (size_t)std::min(blocksize, filesize - offset);

    if (!targetfile->Read(offset, buffer, length))
    {
      targetfile->Close();
      return false;
    }

    if (length < blocksize)
      memset(&buffer[length], 0, (size_t)blocksize - length);

    char matched = 0;
    hasher->CheckBlocks(buffer, 1, 0, verificationpacket->VerificationEntry(blocknumber), &matched);

    sb->ClearLocation();
    if (matched)
    {
      sb->SetLocation(targetfile, offset);
      result.blocksfound++;
    }
    else
    {
      intact = false;
    }

    progress.Add(length);
  }

  if (intact)
  {
    std::vector<char> head((size_t)std::min((u64)16384, filesize));

    if (!targetfile->Read(0, head.data(), head.size()))
    {
      targetfile->Close();
      return false;
    }

    FileHasher filehasher(backends, false);
    filehasher.Update(0, head.data(), head.size());

    MD5Hash hashfull;
    MD5Hash hash16k;
    filehasher.GetHashes(filesize, hashfull, hash16k);

    intact = hash16k == sourcefile->GetDescriptionPacket()->Hash16k();
  }

  targetfile->Close();

  if (intact)
    sourcefile->SetCompleteFile(targetfile);

  result.scanned = true;
  result.complete = intact;
  result.blocksneeded = BlocksNeeded(sourcefile);

  if (result.blocksfound > 0 || result.complete)
  {
    result.matchedfilename = sourcefile->FileName();
    result.matchedlocalfilename = sourcefile->TargetFileName();
  }

  if (observer)
    observer->OnFileDone(progress.GetPhase(), result);

  return true;
}

// Verify that all of the reconstructed target files are now correct
bool Par2Repairer::VerifyTargetFiles(const std::string &basepath)
{
  std::atomic<bool> finalresult(true);

  // Verify the target files in alphabetical order
  std::sort(verifylist.begin(), verifylist.end(), SortSourceFilesByFileName);

  u64 mttotalsize = 0;

  for (size_t i=0; i<verifylist.size(); ++i)
  {
    if (verifylist[i])
      mttotalsize += VerifiesInPlace(verifylist[i])
                     ? RewrittenBytes(verifylist[i], blocksize)
                     : verifylist[i]->GetDescriptionPacket()->FileSize();
  }
  ProgressMeter<u64> progress(mttotalsize, phVerifyingRepair, observer);

  // Iterate through each file in the verification list
  foreach_parallel(verifylist, FileThreads(verifylist.size()), [&](Par2RepairerSourceFile *sourcefile)
  {
    if (IsCancelled())
      return;

    if (VerifiesInPlace(sourcefile))
    {
      if (!VerifyInPlaceFile(sourcefile, progress))
        finalresult = false;
      return;
    }

    DiskFile *targetfile = sourcefile->GetTargetFile();

    // Close the file
    if (targetfile->IsOpen())
      targetfile->Close();

    // Mark all data blocks for the file as unknown
    std::vector<DataBlock>::iterator sb = sourcefile->SourceBlocks();
    for (u32 blocknumber=0; blocknumber<sourcefile->BlockCount(); blocknumber++)
    {
      sb->ClearLocation();
      ++sb;
    }

    // Say we don't have a complete version of the file
    sourcefile->SetCompleteFile(0);

    // Re-open the target file
    if (!targetfile->Open())
    {
      finalresult = false;
      return;
    }

    // Verify the file again
    if (!VerifyDataFile(targetfile, sourcefile, basepath, progress))
      finalresult = false;

    // Close the file again
    targetfile->Close();
  });

  // Find out how much data we have found
  UpdateVerificationResults();

  return finalresult;
}

// Delete all of the partly reconstructed files, and put back the damaged
// files which were renamed out of their way
bool Par2Repairer::DeleteIncompleteTargetFiles(void)
{
  std::vector<Par2RepairerSourceFile*>::iterator sf = verifylist.begin();

  // Iterate through each file in the verification list
  while (sf != verifylist.end())
  {
    Par2RepairerSourceFile *sourcefile = *sf;
    if (sourcefile->GetTargetExists())
    {
      DiskFile *targetfile = sourcefile->GetTargetFile();

      // A file being repaired in place is kept as it is
      if (0 != inplacefiles.count(targetfile))
      {
        if (targetfile->IsOpen())
          targetfile->Close();

        if (inplacewritten)
        {
          std::string path;
          std::string name;
          DiskFile::SplitFilename(targetfile->FileName(), path, name);

          errorlog.Warn(wcInPlaceIncomplete,
                        "Not deleting \"" + name + "\": it was being repaired in place"
                        " and may now be incomplete.  Its undamaged data was not"
                        " overwritten, so the same repair can safely be run again.",
                        targetfile->FileName());
        }

        ++sf;
        continue;
      }

      // A stored file is never deleted
      if (sourcefile->IsStored())
      {
        if (targetfile->IsOpen())
          targetfile->Close();

        ++sf;
        continue;
      }

      // Close and delete the file
      if (targetfile->IsOpen())
        targetfile->Close();
      targetfile->Delete();

      // Forget the file
      diskFileMap.Remove(targetfile);
      delete targetfile;

      // There is no target file
      sourcefile->SetTargetExists(false);
      sourcefile->SetTargetFile(0);
    }

    ++sf;
  }

  // Put back the damaged files which were renamed out of their way, where
  // nothing has been left at the name
  for (size_t i = backuplist.size(); i-- > 0; )
  {
    DiskFile *backup = backuplist[i];

    auto original = backupnames.find(backup);
    if (original == backupnames.end() || DiskFile::FileExists(original->second))
      continue;

    if (backup->IsOpen())
      backup->Close();

    diskFileMap.Remove(backup);

    const bool restored = backup->Rename(original->second);

    bool success = diskFileMap.Insert(backup);
    assert(success);
    (void)success;

    if (restored)
    {
      backupnames.erase(original);
      backuplist.erase(backuplist.begin() + i);
    }
  }

  return true;
}

} // namespace par2
