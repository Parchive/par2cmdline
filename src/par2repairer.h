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

#ifndef __PAR2REPAIRER_H__
#define __PAR2REPAIRER_H__

#include <atomic>
#include <set>

namespace par2
{

class Par2Repairer
{
public:
  explicit Par2Repairer(const Backends &backends = Backends());
  ~Par2Repairer(void);

  // Test whether a filename has a .par2 / .PAR2 / .Par2 extension
  static bool IsPar2Filename(const std::string &filename);

  // Ask the operation in progress to stop as soon as it can, from any thread.
  // The work then returns eCancelled, having removed any partly written files.
  // The flag stays set, so it must be cleared before reusing this object.
  void Cancel(void) {cancelled.store(true, std::memory_order_relaxed);}
  void ClearCancel(void) {cancelled.store(false, std::memory_order_relaxed);}
  bool IsCancelled(void) const {return cancelled.load(std::memory_order_relaxed);}

  // Set an observer to be notified of progress and per-file results.
  // Pass 0 to stop reporting. The observer must outlive this object.
  void SetObserver(Par2Observer *_observer)
  {
    observer = _observer;
    errorlog.SetObserver(_observer);
  }

  // How much detail of the work the observer is given
  void SetVerbosity(const Verbosity _verbosity) {verbosity = _verbosity;}


  // Why the last operation failed, and forgetting it before the next one
  bool GetLastError(Par2Error *error) const {return errorlog.First(error);}
  void ClearLastError(void) {errorlog.Clear();}

  // What the packets loaded so far describe. False until the critical
  // packets have been read.
  bool GetSetInfo(Par2SetInfo *info) const;

  // List the files the loaded packets describe. Available once packets have
  // been loaded and prepared.
  bool GetFileInfo(std::vector<Par2FileInfo> *files) const;

  // The CRC32 the set records for each block of the named file, one entry per
  // block starting at block 0, and the MD5 of each when md5s is given. False
  // when the set does not describe that file, or describes it without a
  // verification packet.
  bool GetBlockChecksums(const std::string &filename,
                         std::vector<u32> *crcs,
                         std::vector<std::array<u8, 16> > *md5s = 0) const;

  // Which blocks of the named file the last verification found in that file at
  // their own offsets, one entry per block starting at block 0. False when the
  // set does not describe that file, or describes it without a verification
  // packet, when the file was not there to be scanned, and when no block of it
  // was found at its own offset.
  bool GetFoundBlocks(const std::string &filename,
                      std::vector<bool> *blocks) const;

  // The numbers behind the last verification
  bool GetVerifyResult(Par2VerifyResult *result) const;

  // The source file of that name, or 0 when the set does not describe one or
  // describes it without a verification packet
  Par2RepairerSourceFile *FindSourceFile(const std::string &filename) const;

  // The files a repair renamed out of the way
  bool GetBackupFiles(std::vector<std::string> *files) const;
  bool GetRenamedFiles(std::vector<std::pair<std::string, std::string> > *files) const;

  // Accept the caller's word on the blocks of the named file, so that what it
  // already knows is not read and hashed again. The name is the one reported
  // by GetFileInfo and blocks must have one entry per block of that file: a
  // block kbPresent is taken without being read, one kbMissing is neither read
  // nor looked for, and one kbUnknown is looked for as usual.
  //
  // An empty vector forgets what was said about the file.
  //
  // The blocks are trusted without being verified. Supplying a block as
  // present which is not intact will silently produce incorrect output.
  //
  // False when the set is known and does not describe a file of that name, or
  // describes it with a different number of blocks.
  bool SetKnownBlocks(const std::string &filename, const std::vector<KnownBlock> &blocks);

  // Accept the caller's word on which bytes of the named file are damaged. A
  // block the verify does not find is then rebuilt only within its ranges,
  // when its file is repaired in place. An empty vector forgets what was said
  // about the file.
  //
  // False when the set is known and does not describe a file of that name.
  bool SetDamagedRanges(const std::string &filename, const std::vector<Par2ByteRange> &ranges);
  void ForgetDamagedRanges(void) {damagedranges.clear();}

  // Whether a range the caller gave lies within the file
  bool HasDamagedRange(const Par2RepairerSourceFile *sourcefile) const;

  // Whether a repair writes into the damaged files
  void SetInPlaceRepair(const bool _inplacerepair) {inplacerepair = _inplacerepair;}

  // The recovery blocks a repair needs, which is missingblockcount unless
  // ranges reduce it
  u32 RecoveryBlocksNeeded(void) const;

protected:
  // Steps in verifying and repairing files:

  // Use the blocks the caller has vouched for instead of scanning the file
  bool TakeKnownBlocks(DiskFile               *diskfile,
                       Par2RepairerSourceFile *sourcefile,
                       std::vector<char>      &matched,
                       std::vector<char>      &searchable,
                       u32                    &matchcount);

  // Load packets from a PAR2 file, the files named after it, and the extra files.
  // opened, when given, is cleared if the PAR2 file itself could not be opened.
  bool LoadPackets(const std::string &parfilename,
                   const std::vector<std::string> &extrafiles,
                   bool reread = false,
                   bool *opened = 0);
  // Work out what the packets loaded so far describe
  Result PreparePackets(void);

  // Apply the -t and -T thread counts, zero leaving either alone
  void ApplyThreadCounts(const u32 _nthreads, const u32 _filethreads);

  // Apply the -m memory limit, which bounds the buffers a scan reads into
  void ApplyMemoryLimit(const size_t _memorylimit) {scanmemorylimit = _memorylimit;}

  // Scan one file, replacing whatever an earlier scan of it found
  Result ScanFile(const std::string &filename, const std::string &basepath);

  // Verify the source files and work out whether a repair is needed
  Result VerifyFiles(const std::string &basepath,
                     std::vector<std::string> &extrafiles,
                     const bool renameonly);
  // Rebuild whatever is missing or damaged
  Result RepairFiles(const size_t memorylimit, const std::string &basepath,
                     bool verifyafter = true, const bool inplacerepair = false);

  // A packet read from a PAR2 file. Only the member for its type is set.
  struct LoadedPacket
  {
    MD5Hash                                setid;
    std::unique_ptr<RecoveryPacket>        recovery;
    std::unique_ptr<VerificationPacket>    verification;
    std::unique_ptr<DescriptionPacket>     description;
    std::unique_ptr<MainPacket>            main;
    std::unique_ptr<CreatorPacket>         creator;
    std::unique_ptr<UnicodeFilenamePacket> unicodename;
  };

  // A packet found by its magic and length, and what checking its hash found
  struct FoundPacket
  {
    enum State {unchecked, cancelled, invalid, valid};

    u64           offset = 0;
    PACKET_HEADER header;
    State         state = unchecked;
  };

  // Finds, checks and loads the packets of an opened PAR2 file, reading through
  // buffer
  struct PacketReader
  {
    DiskFile *diskfile;
    u64       filesize;
    u8       *buffer;
    size_t    buffersize;

    // Find the next packet at or after offset whose header has the magic and a
    // usable length, false when there is none
    bool Find(u64 &offset, PACKET_HEADER &header) const;
    // Check a found packet's hash with md5, from data when it holds the whole
    // packet
    void Check(FoundPacket &found, const u8 *data, MD5Stream &md5) const;
    // Load a checked packet, false if it is not of a type the set uses
    bool Load(const FoundPacket &found, LoadedPacket &packet) const;
  };

  // What reading one PAR2 file found, before it is added to the set
  struct PacketFile
  {
    std::string               filename;
    DiskFile                 *diskfile = 0;     // Set beforehand to the one diskFileMap holds, if any
    std::unique_ptr<DiskFile> created;          // Set when diskfile is new
    bool                      read = false;     // Whether it was opened and read
    bool                      finished = false; // Whether its reading is over, read or not
    bool                      cutshort = false; // A cancel stopped the reading before its end
    u64                       filesize = 0;
    std::vector<LoadedPacket> packets;
  };

  // Load packets from the specified file, clearing opened if it could not be opened
  bool LoadPacketsFromFile(const std::string &filename, bool reread = false, bool *opened = 0);
  // Load packets from several files at once
  void LoadPacketsFromFiles(const std::vector<std::string> &filenames);
  // Whether a PAR2 file has already been read
  bool PacketFileAlreadyLoaded(const std::string &filename, bool reread);
  // Open a PAR2 file to be read, false if it cannot be
  bool OpenPacketFile(PacketFile &file);
  // Read the packets of an opened PAR2 file and close it, checking their hashes
  // on pool when there is one with no more than budget bytes of the file in
  // memory at once. Safe to run on several files at once.
  void ReadPacketFile(PacketFile &file, ProgressMeter<u64> &progress, TaskPool *pool,
                      size_t budget);
  // Add what was read from a PAR2 file to the set
  void AddPacketFile(PacketFile &file);
  // Add a packet to the set, taking ownership of it, false if it is not used
  bool AddRecoveryPacket(RecoveryPacket *packet);
  bool AddDescriptionPacket(DescriptionPacket *packet);
  bool AddVerificationPacket(VerificationPacket *packet);
  bool AddMainPacket(MainPacket *packet);
  bool AddCreatorPacket(CreatorPacket *packet);
  bool AddUnicodeFilenamePacket(UnicodeFilenamePacket *packet, const std::string &filename);

  // Load packets from other PAR2 files with names based on the original PAR2 file
  bool LoadPacketsFromOtherFiles(std::string filename);

  // Load packets from any other PAR2 files whose names are given on the command line
  bool LoadPacketsFromExtraFiles(const std::vector<std::string> &extrafiles);

  // Check that the packets are consistent and discard any that are not
  bool CheckPacketConsistency(void);

  // Use the information in the main packet to get the source files
  // into the correct order and determine their filenames
  bool CreateSourceFileList(void);

  // Determine the total number of DataBlocks for the recoverable source files
  // The allocate the DataBlocks and assign them to each source file
  bool AllocateSourceBlocks(void);

  // Create a verification hash table for all files for which we have not
  // found a complete version of the file and for which we have
  // a verification packet
  bool PrepareVerificationHashTable(void);

  // Compute the table for the sliding CRC computation
  bool ComputeWindowTable(void);

  // Attempt to verify all of the source files
  bool VerifySourceFiles(const std::string &basepath, std::vector<std::string>& extrafiles);

  // Scan any extra files specified on the command line
  bool VerifyExtraFiles(const std::vector<std::string> &extrafiles, const std::string &basepath, const bool renameonly);

  // Set up the tables a scan needs, once
  bool PrepareForScanning(void);

  // Ask the storage which source files it holds, unless it has been asked
  // since the packets were prepared and again is false
  void ResolveStorage(const bool again);

  // Refuse the options a stored file cannot be scanned with, recording which
  bool RefuseForStorage(const bool renameonly);

  // Open the file at pathname, through the storage when it holds the source
  // file. Null when it does not exist, and when it could not be opened, which
  // is recorded.
  DiskFile *OpenSourceFile(Par2RepairerSourceFile *sourcefile, const std::string &pathname);

  // An open DiskFile fronting a source file's StorageFile
  DiskFile *StoredDiskFile(Par2RepairerSourceFile *sourcefile, std::unique_ptr<StorageFile> file);

  // Forget what a scan of this file found: the blocks it supplied and its
  // place as a target or complete file
  void DiscardScannedFile(DiskFile *diskfile);

  // What the files scanned so far add up to, as a verify of the set says it
  Result ScanOutcome(void);

  // Whether a file of the set is missing or has nothing found, or the recovery
  // blocks fall short
  bool ExtraFilesNeeded(void) const;

  // Attempt to match the data in the DiskFile with the source file, reporting
  // the file to the observer for as long as the match takes
  bool VerifyDataFile(DiskFile *diskfile, Par2RepairerSourceFile *sourcefile, const std::string &basepath, ProgressMeter<u64> &progress, const bool renameonly = false);

  // The match itself. sourcefile is changed when the data belongs to another
  // file of the set, and blocksfound is how many of its blocks were found.
  bool MatchDataFile(DiskFile *diskfile, Par2RepairerSourceFile *&sourcefile, const std::string &basepath, ProgressMeter<u64> &progress, const bool renameonly, Par2FileResult &result);

  // Check the blocks of a source file at the offsets where they are expected
  // to be found. One thread reads the file in order while the others check the
  // blocks it has read. This is much faster than the sliding window scan below,
  // and what it does not find narrows that scan down to the parts of the file
  // which are not where they should be.
  bool ScanDataFileAligned(DiskFile               *diskfile,    // [in]     The file being scanned
                           ProgressMeter<u64>     &progress,    // [in]
                           Par2RepairerSourceFile *sourcefile,  // [in]     The file it should match
                           std::vector<char>      &matched,     // [out]    One entry per block
                           u32                    &matchcount,  // [out]
                           MD5Hash                &hashfull,    // [out]    Only set when the whole hash is wanted
                           MD5Hash                &hash16k);    // [out]

  // Perform a sliding window scan of the DiskFile looking for blocks of data that
  // might belong to any of the source files (for which a verification packet was
  // available). If a block of data might be from more than one source file, prefer
  // the one specified by the "sourcefile" parameter. If the first data block
  // found is for a different source file then "sourcefile" is changed accordingly.
  bool ScanDataFile(DiskFile                *diskfile,   // [in]     The file being scanned
                    std::string             basepath,    // [in]
                    ProgressMeter<u64>      &progress,   // [in]
                    const bool              renameonly,  // [in]     Only look for perfect matches
                    Par2RepairerSourceFile* &sourcefile, // [in/out] The source file matched
                    MatchType               &matchtype,  // [out]    The type of match
                    MD5Hash                 &hashfull,   // [out]    The full hash of the file
                    MD5Hash                 &hash16k,    // [out]    The hash of the first 16k
                    Par2FileResult          &result);    // [out]    What the scan found

  // Find out how much data we have found
  void UpdateVerificationResults(void);

  // Tell the observer of each file the repair has written in full
  void ReportWritten(void);

  // The bytes the regions of the repair wrote to a file
  u64 WrittenBytes(const DiskFile *targetfile) const;

  // A damaged file a repair could write into, and why it cannot be repaired
  // in place, empty where it can
  struct InPlaceCandidate
  {
    Par2RepairerSourceFile *sourcefile;
    std::string             refusal;
  };
  std::vector<InPlaceCandidate> InPlaceCandidates(void) const;

  // Open for update the damaged files which can be repaired in place. False,
  // which is recorded, when a stored file cannot be.
  bool OpenInPlaceTargetFiles(void);

  // Whether a file repaired in place is verified by reading back only the
  // blocks the repair wrote, and verify it that way
  bool VerifiesInPlace(const Par2RepairerSourceFile *sourcefile) const;
  bool VerifyInPlaceFile(Par2RepairerSourceFile *sourcefile, ProgressMeter<u64> &progress);

  // Rename any damaged or missnamed target files.
  bool RenameTargetFiles(const std::string &basepath);

  // Work out which files are being repaired, create them, and allocate
  // target DataBlocks to them, and remember them for later verification.
  bool CreateTargetFiles(void);

  // Create a missing stored file through the storage. Null, which is
  // recorded, when it could not be created.
  DiskFile *CreateStoredFile(Par2RepairerSourceFile *sourcefile);

  // Create a missing file on disk. Null, which is recorded, when it could not
  // be created.
  DiskFile *CreateDiskFile(const std::string &filename, const u64 filesize);

  // A byte range within every block which is repaired as one, and the source
  // blocks erased in it
  struct RepairRegion
  {
    u64                        offset = 0;
    u64                        length = 0;
    std::vector<bool>          present;         // Whether each source block is read here or rebuilt
    std::vector<DataBlock*>    outputblocks;    // Which DataBlocks have to be calculated using RS
    std::vector<DataBlock*>    recoveryblocks;  // The recovery blocks read, in the order they are submitted
    const ErasureSolution     *solution = 0;    // How the output blocks are rebuilt
    bool                       ownfactors = false; // Whether the processor works the coefficients out itself
    std::unique_ptr<Processor> processor;       // Multiplies the input blocks by the region's matrix
  };

  // Divide the blocks into the regions a repair works through, and work out
  // where each block is read from, which blocks are copied directly to the
  // output, and which each region rebuilds. A block not found in a file
  // repaired in place, which a range of that file touches, is rebuilt only in
  // the regions its ranges cover.
  void PlanRegions(void);

  // Cut the blocks into regions, by the ranges of the files among inplace
  std::vector<DamageRegion> DamagedRegionsFor(const std::set<DiskFile*> &inplace) const;

  // Solve the Reed Solomon matrix for a region, offering the erasures to the
  // processor when there is one, and note the recovery blocks it reads.
  Result SolveRegion(RepairRegion &region, Processor *offeredto);

  // Allocate memory buffers for reading and writing data to disk, in chunks
  // small enough that the output of every region fits the memory limit.
  bool AllocateBuffers(size_t memorylimit);

  // The threads each region's processor works with: one for each region which
  // rebuilds blocks, and those left over shared among them by the bytes each
  // rebuilds
  std::vector<u32> ThreadShares(void) const;

  // Build the processor for a region, with threads to work with, for chunks of
  // the size AllocateBuffers chose cut to the region
  bool BuildProcessor(size_t memorylimit, RepairRegion &region, u32 threads);

  // Read the chunk of every block once, process the part of it each region
  // covers through that region's matrix, and write what is rebuilt to disk.
  bool ProcessData(u64 blockoffset, size_t blocklength, ProgressMeter<u64> &progress);

  // Verify that all of the reconstructed target files are now correct
  bool VerifyTargetFiles(const std::string &basepath);

  // Delete all of the partly reconstructed files
  bool DeleteIncompleteTargetFiles(void);

  // Make the buffers the files being scanned read into, or give them up when
  // no file will have its blocks checked where they are expected to be
  void ResetScanBuffers(const size_t filecount, const u64 filesize = 0);

  // The pool that checks blocks and packets, made on first use, or null when
  // there are fewer than two threads to run it with
  TaskPool* CheckingPool(void);

  // The number of files to read at once, which is what limits how many are
  // open at a time rather than how much of the work they get
  u32                                 FileThreads(size_t filecount) const
    {return (u32)std::max<size_t>(1, std::min<size_t>(filethreads, filecount));}

protected:
  ErrorLog errorlog;  // Why the last operation failed

  const Backends backends;                  // The implementations the application supplied

  Par2Observer *observer;                   // Notified of progress, or 0
  Verbosity verbosity;                      // How much detail it is given

  std::atomic<bool> cancelled;              // Set by Cancel from any thread

  u32                       packetsloaded;           // Useable packets read so far

  // Blocks the caller has vouched for, keyed by the name the set records
  std::map<std::string, std::vector<KnownBlock> > knownblocks;

  // Byte ranges the caller says are damaged, keyed by the name the set records
  std::map<std::string, std::vector<Par2ByteRange> > damagedranges;

  // The source files by the name each has on this system
  std::map<std::string, Par2RepairerSourceFile*> sourcefilesbyname;

  std::string               searchpath;              // Where to find files on disk

  std::string               basepath;

  u32 totalthreads;            // Number of threads the whole repair may use
  u32 filethreads;             // Number of files to read at once
  size_t scanmemorylimit;      // Memory the buffers a scan reads into may use

  // The threads which check the blocks of every file being read, the buffers
  // those files read into, and how many files are being read at the moment
  std::unique_ptr<TaskPool> blockpool;
  BufferPool                scanbuffers;
  std::atomic<u32>          activereaders;

  bool                      skipdata;                // Should we skip data whilst scanning
  u64                       skipleaway;              // The leaway +/- we should allow whilst scanning
  bool                      fullhash;                // Should the whole of each file be hashed too
  bool                      extrafilesskipped;       // Whether the last verify left extra files unsearched
  bool                      anyvouched;              // Whether any blocks were vouched present through SetKnownBlocks
  bool                      inplacerepair;           // Whether a repair will be in place
  bool                      inplacewritten;          // Whether a repair has started writing into files repaired in place

  bool                      firstpacket;             // Whether or not a valid packet has been found.
  MD5Hash                   setid;                   // The SetId extracted from the first packet.
  u64                       totaldatasize;           // Total size of the recoverable files

  std::map<u32, RecoveryPacket*> recoverypacketmap;       // One recovery packet for each exponent value.
  MainPacket               *mainpacket;              // One copy of the main packet.
  CreatorPacket            *creatorpacket;           // One copy of the creator packet.

  DiskFileMap               diskFileMap;
  std::mutex                diskFileMapMutex;        // Guards diskFileMap while files are verified in parallel.
  std::mutex                extraFilesMutex;         // Guards the caller's list of extra files.
  std::mutex                blockClaimMutex;         // Held while a scan chooses and claims a source block.

  // The PAR2 files packets were read from, and whether each was read to its end
  std::map<const DiskFile*, bool> packetfiles;

  // The PAR2 files read to their end which held nothing new
  std::set<std::string> emptypar2files;

  std::map<MD5Hash,Par2RepairerSourceFile*> sourcefilemap;// Map from FileId to SourceFile
  std::vector<Par2RepairerSourceFile*>      sourcefiles;  // The source files
  std::map<std::string, Par2RepairerSourceFile*> sourcefilesbytarget; // The source file expected at each canonical path
  std::vector<Par2RepairerSourceFile*>      verifylist;   // Those source files that are being repaired
  std::vector<DiskFile*>                    backuplist;   // Those source files backups
  std::map<const DiskFile*, std::string>    backupnames;  // What each backup was called before it was renamed
  // What each renamed file was found as, keyed by the name the set records
  std::map<std::string, std::string>        renamedlist;
  // The source file each file the verify found under another name the set
  // gives it is for, keyed by its path
  std::map<std::string, Par2RepairerSourceFile*> othernamedfiles;
  std::set<DiskFile*>                       inplacefiles; // Those target files being repaired in place
  std::list<std::string>                    par2list;     // list of par2 files

  u64                       blocksize;               // The block size.
  u64                       chunksize;               // How much of a block can be processed.
  u32                       sourceblockcount;        // The total number of blocks
  u32                       availableblockcount;     // How many undamaged blocks have been found
  u32                       missingblockcount;       // How many blocks are missing

  bool                      blocksallocated;         // Whether or not the DataBlocks have been allocated
  std::vector<DataBlock>    sourceblocks;            // The DataBlocks that will be read from disk
  std::vector<DataBlock>    targetblocks;            // The DataBlocks that will be written to disk

  u32                       windowtable[256];        // Table for sliding CRCs

  bool                            scanningprepared;        // Whether the tables a scan needs have been built
  bool                            storageresolved;         // Whether the storage has been asked which files it holds
  bool                            blockverifiable;         // Whether and files can be verified at the block level
  VerificationHashTable           verificationhashtable;   // Hash table for block verification
  std::list<Par2RepairerSourceFile*>   unverifiablesourcefiles; // Files that are not block verifiable

  u32                       completefilecount;       // How many files are fully verified
  u32                       renamedfilecount;        // How many files are verified but have the wrong name
  u32                       damagedfilecount;        // How many files exist but are damaged
  u32                       missingfilecount;        // How many files are completely missing

  std::vector<RepairRegion> regions;                 // What a repair works through, in order
  std::vector<DataBlock*>   readblocks;              // Where each source block is read from, null for nowhere
  std::vector<DataBlock*>   copyblocks;              // Where each source block is copied to, null for nowhere
  ErasureSolutions          erasuresolutions;        // The matrix for each erased set

  ReedSolomon<Galois16>     rs;                      // Multiplies for the reference processor

  void                     *transferbuffer;          // Input blocks in flight (chunksize * NUM_TRANSFER_BUFFERS)
  void                     *outputbuffer;            // Buffer for writing DataBlocks (chunksize)
};

} // namespace par2

#endif // __PAR2REPAIRER_H__
