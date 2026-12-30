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

#ifndef PAR2_LIBPAR2_H
#define PAR2_LIBPAR2_H

#include <array>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <par2/types.h>
#include <par2/processor.h>
#include <par2/hasher.h>
#include <par2/backends.h>

namespace par2
{


typedef enum
{
  scUnknown = 0,
  scVariable,      // Each PAR2 file will have 2x as many blocks as previous
  scLimited,       // As scVariable, but no PAR2 file holds more blocks than
                   // the largest source file has
  scUniform        // All PAR2 files the same size
} Scheme;


// What a par2 operation returns, which is also the tool's exit code
typedef enum Result
{
  eSuccess                     = 0,

  eRepairPossible              = 1,  // Data files are damaged and there is
                                     // enough recovery data available to
                                     // repair them.

  eRepairNotPossible           = 2,  // Data files are damaged and cannot be
                                     // repaired: there is insufficient recovery
                                     // data available, they are not recoverable
                                     // files, or an ErrorCode says why.

  eInvalidCommandLineArguments = 3,  // There was something wrong with the
                                     // command line arguments, or with a
                                     // setting a create was given

  eInsufficientCriticalData    = 4,  // The PAR2 files did not contain sufficient
                                     // information about the data files to be able
                                     // to verify them.

  eRepairFailed                = 5,  // Repair completed but the data files
                                     // still appear to be damaged.


  eFileIOError                 = 6,  // An error occurred when accessing files
  eLogicError                  = 7,  // In internal error occurred
  eMemoryError                 = 8,  // Out of memory

  eCancelled                   = 9,  // The operation was cancelled by the
                                     // caller before it completed

} Result;


// Why an operation failed, refining the Result it returned.
//
// Every Result which reports a failure carries one, and eSuccess and
// eCancelled never do. The Results which report damage - eRepairPossible,
// eRepairNotPossible and eRepairFailed - are described by GetVerifyResult, and
// carry one only when something went wrong with a particular file on the way
// there, such as a data file which could not be read, or when a repair has
// enough recovery blocks but they cannot rebuild what is missing or a file held
// in storage cannot be repaired in place.
typedef enum ErrorCode
{
  ecNone = 0,                   // Nothing failed

  // The application asked for something that cannot be honoured
  ecNotVerified = 1,            // A repair before anything was verified,
                                // or a repair over a file never scanned
  ecInvalidSetting = 2,         // A setting a create was given cannot be used

  // The PAR2 files
  ecPar2FileMissing = 3,        // The named PAR2 file is not there, and the files
                                // named after it carried nothing new either
  ecMainPacketMissing = 4,      // Nothing read so far says what the set contains

  // What the set describes
  ecFileDescriptionMissing = 5, // The set names a recoverable file it carries no
                                // description of
  ecDuplicateSourceFile = 6,    // Two of the set's files are one file on disk
  ecTooManySourceBlocks = 7,    // The set needs more blocks than can be held

  // Reading and writing
  ecFileOpenFailed = 8,
  ecFileCreateFailed = 9,
  ecFileRenameFailed = 10,
  ecFileReadFailed = 11,
  ecFileWriteFailed = 12,

  ecOutOfMemory = 13,           // A buffer could not be allocated
  ecProcessorFailed = 14,       // The compute implementation could not do the work

  ecInternalError = 15,         // An invariant the library relies on did not hold

  ecRecoveryUnsolvable = 16,    // The recovery blocks a repair has are enough in
                                // number but cannot rebuild the missing blocks

  ecStorageUnsupported = 17,    // An option cannot be used with a file held in
                                // storage, and the message says which

  ecNotRepairableInPlace = 18,  // A file held in storage cannot be repaired in
                                // place, and the message says why

  ecBackendMissing = 19,        // A backend was needed which the library was built
                                // without and the application did not supply

} ErrorCode;


// Why an operation failed.
struct Par2Error
{
  ErrorCode code{};       // ecNone when nothing failed
  std::string message;    // One line, without a trailing newline. May be empty.
  std::string filename;   // The absolute path of the file it concerns, empty
                          // when it concerns none
};


// Something worth knowing which did not stop the work. Unlike an error it is
// only reported as it happens, through Par2Observer::OnWarning, because
// nothing about the outcome depends on it.
typedef enum WarningCode
{
  wcNone = 0,

  // A name the set records which this system may not accept as it stands: it
  // holds a character, a separator or a drive letter which some systems
  // reserve, it climbs out of the directory with "..", or it is over 255
  // characters long
  wcFilenameUnsafe = 1,

  // The name a file will be written under is not the name the set records,
  // because the recorded one could not be used as it stands or is in a code
  // page rather than UTF-8
  wcFilenameChanged = 2,

  // A read or a write moved fewer bytes than were asked for, and the rest was
  // tried again. Only Windows reports these: elsewhere it is an error.
  wcIncompleteWrite = 3,
  wcIncompleteRead = 4,

  // A packet which disagrees with the rest of the set was left out of it: a
  // recovery block of the wrong size, or a file whose packets disagree about
  // how many blocks it has
  wcPacketDiscarded = 5,

  // A complete copy of a file found under another name could not be renamed
  // into place, such as one on another volume, so its blocks are copied there
  // instead and the copy is left where it is
  wcRenameFailed = 6,

  // A damaged file a repair was asked to rebuild in place is written as a new
  // copy instead, and the message says why
  wcNotRepairedInPlace = 7,

  // A repair which stopped left a file it was rebuilding in place as it was,
  // rather than deleting it as it would a new copy
  wcInPlaceIncomplete = 8,

} WarningCode;


// Which step of the work a progress report belongs to. Each step runs its own
// count up to 1000, from its first report above 0, and a step with nothing to
// do is not reported at all.
typedef enum Phase
{
  phLoading = 0,         // Reading the packets of PAR2 files
  phHashing = 1,         // Reading the source files a create was given
  phScanning = 2,        // Checking what is on disk against what the set records
  phConstructing = 3,    // Building the Reed Solomon matrix
  phSolving = 4,         // Solving it, which only a repair with missing blocks needs
  phProcessing = 5,      // Computing recovery data, or rebuilding missing blocks
  phVerifyingRepair = 6, // Reading back what a repair has just written
  phWriting = 7,         // A file the work wrote: a PAR2 file a create made, or
                         // a file a repair rebuilt

} Phase;


// What the caller knows of one block of a file, for SetKnownBlocks
typedef enum KnownBlock
{
  kbUnknown = 0,         // Nothing: it is looked for in the file as usual
  kbPresent = 1,         // Intact at its own offset: taken without being read
  kbMissing = 2,         // Not in the file: neither read nor looked for

} KnownBlock;


// A run of bytes in a file, for SetDamagedRanges
struct Par2ByteRange
{
  u64 offset{};          // From the start of the file
  u64 length{};
};


// How much detail of the work the observer is given through OnDetail, each
// level taking in those below it
typedef enum Verbosity
{
  vbNone = 0,            // None, which is where a handle starts
  vbVerbose = 1,         // Where a scan found no data, the -v option
  vbDebug = 2,           // How the work is going about it, the -vv option

} Verbosity;


// Something worth knowing which did not stop the work.
struct Par2Warning
{
  WarningCode code{};
  std::string message;    // One line, without a trailing newline
  std::string filename;   // The file it concerns, empty when it concerns none:
                          // the name the set records for wcFilenameUnsafe,
                          // wcFilenameChanged and wcPacketDiscarded, and its
                          // absolute path otherwise
  std::string detail;     // Lines which say more of it, each ending in a
                          // newline, and empty when there is nothing more
};


// What a PAR2 set describes, known once its packets have been loaded
struct Par2SetInfo
{
  std::array<u8, 16> setid{};   // The recovery set id, an MD5 in the order its
                                // bytes are stored
  u64 blocksize{};              // Size of each block
  u32 datablockcount{};         // Number of blocks in the recovery set
  u32 recoveryblockcount{};     // Recovery blocks read so far, which each
                                // AddPar2File may add to
  u32 recoverablefilecount{};   // Files that can be repaired
  u32 otherfilecount{};         // Files described but not recoverable
  u64 datasize{};               // Total size of the recoverable files
  std::string creator;          // The client that created the set, as the
                                // first creator packet read records it, and
                                // empty where none was found
};


// One of the files a PAR2 set describes
struct Par2FileInfo
{
  std::string filename;         // The name the set records for the file
  std::string localfilename;    // Where that file belongs on this system
  u64 filesize{};               // Size of the file
  u32 blockcount{};             // Blocks the file is divided into, 0 when no
                                // verification packet for it has been read,
                                // as for a file that cannot be recovered
  std::array<u8, 16> hashfull{};  // MD5 of the whole file, in the order its bytes
                                // are stored
  std::array<u8, 16> hash16k{}; // MD5 of its first 16k, which is what
                                // identifies a file whose name is unknown
};

// filename is the name the set records: the one in the file's unicode filename
// packet, as UTF-8, when the set has one which holds UTF-16, and otherwise
// exactly the bytes of its file description packet, which need not be UTF-8.
// It is the same on every system and is how the other calls name the file, so
// they take it back unchanged. Nothing checks it, so it must not be trusted as
// a path: it may be absolute, climb out with "..", or hold characters this
// system will not take.
// localfilename is the one to open or write, since an absolute path or one
// climbing out with ".." is defused before it is reported.
//
// Either may still contain a directory separator, since a set may describe
// files in subdirectories. localfilename is not necessarily the basepath and
// one path component, and the last component of filename is not necessarily
// unique within the set.
//
// localfilename is the basepath followed by the defused form of filename,
// absolute, and available as soon as the packets describing the file have been
// read. The library hands it to the system as it stands, which on Windows
// means as UTF-8.
//
// A file which is on disk under its description packet's name rather than its
// unicode one is found by Verify as an extra file which matches it, and a
// repair renames it.


// What a verify found, and what it would take to repair it
struct Par2VerifyResult
{
  u32 completefilecount{};      // Files that are intact
  u32 renamedfilecount{};       // Files that are intact under another name
  u32 damagedfilecount{};       // Files that exist but are damaged
  u32 missingfilecount{};       // Files that are not there at all
  u32 availableblockcount{};    // Data blocks found
  u32 missingblockcount{};      // Data blocks that would have to be rebuilt
  u32 recoveryblockcount{};     // Recovery blocks available to rebuild them
  u32 recoveryblocksneeded{};   // Recovery blocks a repair needs, which is
                                // missingblockcount unless damaged ranges
                                // make it fewer
  bool extrafilesskipped{};     // Extra files that exist, other than PAR2 files
                                // and the set's own files, were not searched
};


// What checking one file found, as OnFileDone reports it
struct Par2FileResult
{
  std::string filename;         // The name OnFile gave it
  std::string localfilename;    // The file on this system, absolute
  bool exists{};                // False when there was no file to read
  u64 filesize{};               // Its size, when it exists
  bool target{};                // Read as the file the set names at this
                                // path, rather than as an extra file
  bool scanned{};               // A verdict on its blocks was reached
  u32 blocksfound{};            // Blocks of the set found in it
  u32 blocksneeded{};           // Blocks of the file they belong to
  bool complete{};              // It is that file, whole and unchanged
  std::string matchedfilename;  // The name the set records for the file
                                // its blocks belong to, or the file it
                                // matched whole, and empty when there is
                                // no one such file
  std::string matchedlocalfilename; // Where that file belongs, absolute
  bool severalfiles{};          // Its blocks belong to several of the
                                // set's files
  u32 duplicateblocks{};        // Blocks found which other files had
                                // already supplied
  u64 skippedbytes{};           // Bytes passed over by data skipping
  u32 packetsfound{};           // Packets a PAR2 file held which had not
                                // been read before
  u64 byteswritten{};           // What the work wrote to it, for a file
                                // reported in phWriting
  bool inplace{};               // A file reported in phWriting was repaired
                                // in place, with no backup made of it
};

// scanned is false for a PAR2 file, for a file which is not there, could not
// be read to the end or was written off through SetKnownBlocks, and when the
// set records no block checksums, so that files can only be compared whole. A
// file found complete with no blocks counted was matched that way. A create
// reads every block of each source file, so a file it read is scanned and
// complete. An extra file a rename-only verify stopped scanning is not
// scanned either, and blocksfound counts the blocks it found before stopping.
//
// A file reported in phWriting has blocksfound counting the blocks written to
// it: every block of a file a repair rebuilt, which is written but not yet
// read back, only the blocks a repair in place rewrote, or the recovery blocks
// a PAR2 file holds.


// Receives progress and per-file results from a par2 operation.
//
// Every method has an empty default, so an implementation only overrides what
// it needs. The methods are called from whichever thread is doing the work,
// which may be one of several worker threads, so they must be thread safe, and
// they must not throw.
//
// OnProgress is called with a lock held which the other threads reporting
// progress may wait on, so it should return quickly. A callback may call
// Cancel on the handle it is reporting for, and nothing else of that handle:
// the call it reports on holds the handle until it returns.
class Par2Observer
{
public:
  virtual ~Par2Observer() = default;

  // The recovery set has been identified. A Create only knows this once it has
  // read every source file, so it arrives near the end rather than the start.
  //
  // A verifier reports it again each time AddPar2File reads more of the set.
  virtual void OnSetInfo(const Par2SetInfo &info) {}

  // Work has started on a file: one the set describes, or a PAR2 file being
  // read. Each is followed by an OnFileDone with the same phase, which is the
  // step of the work the file is part of, as OnProgress reports it. The first
  // file of a step can arrive before the step's first progress.
  //
  // filename is the name the set records, as Par2FileInfo describes it, so it
  // is the same on every system and need not be UTF-8.
  // Nothing checks it, so it must not be trusted as a path.
  // A file the set does not name - a PAR2 file, or an extra file offered to a
  // verify - is named as it is on this one, and keeps that name for both
  // reports.
  //
  // Several files are read at once, so a Create's pairs interleave, and the
  // order they arrive in is not the order the set ends up recording them in.
  // phLoading reports a PAR2 file only once it and every file listed before
  // it have been read, so its OnFile and OnFileDone arrive together.
  //
  // phWriting reports each file the work wrote once it is written in full,
  // so its OnFile and OnFileDone arrive together, and it has no progress of
  // its own: the writing is done as part of phProcessing.
  virtual void OnFile(Phase phase, const std::string &filename) {}

  // Progress through one step of the work, in thousandths, running upwards and
  // starting again for each step. phase says which step it is, so an
  // application can name what it is waiting for and can tell a fresh run from
  // a count going backwards.
  //
  // AddPar2File runs phLoading for the PAR2 file it was given, then once for
  // the volumes beside it, which are read together. A Verify runs phScanning,
  // and a second time for the extra files it was given when the repair needs
  // them: a file of the set is missing or has nothing found, or the recovery
  // blocks fall short. A Repair runs phConstructing, then phSolving when
  // blocks are missing, then phProcessing, and then phVerifyingRepair unless
  // it was asked not to read back what it wrote. A processor which works out
  // its own coefficients leaves out phConstructing and phSolving.
  //
  // A Create runs phHashing, then phConstructing and phProcessing, and only
  // phHashing when it was asked for no recovery blocks at all. When the memory
  // allows the files to be hashed during phProcessing, as it usually does,
  // phHashing reports nothing. A processor which works out its own coefficients
  // leaves out phConstructing here too.
  virtual void OnProgress(Phase phase, u32 permille) {}

  // This file has been checked, and result says what it held. A PAR2 file has
  // no blocks of its own to account for, so blocksneeded is zero, blocksfound
  // counts the recovery blocks it added to the set and packetsfound every
  // packet it added.
  virtual void OnFileDone(Phase phase, const Par2FileResult &result) {}

  // Something went wrong. Called once per error as it is found, from the
  // thread that found it, so a caller wanting every error rather than only the
  // first collects them here. The operation may carry on and may still
  // succeed: an error reading one extra file does not fail a verify.
  virtual void OnError(const Par2Error &error) {}

  // Something worth knowing which did not stop the work, most often a filename
  // the set records that this system will not take as it stands. Called once
  // per warning as it is found, from the thread that found it.
  //
  // Nothing else reports these: there is no GetLastWarning, because no outcome
  // depends on them.
  virtual void OnWarning(const Par2Warning &warning) {}

  // A detail of the work, at a verbosity the handle was given through
  // SetVerbosity, as one or more lines of text without a trailing newline,
  // from the thread doing the work. It is meant for a person to read, and its
  // wording may change.
  virtual void OnDetail(Verbosity verbosity, const std::string &text) {}
};


// Verifies and repairs one PAR2 set.
//
// PAR2 files are added one at a time, so a caller which is still collecting
// them can add each as it arrives and ask what the set now describes.
//
// Several of these may be used at once, and one may be called from several
// threads at once. Its calls take turns, each finishing before the next
// starts, so files fed to VerifyFile from several threads are scanned one
// after another. Cancel and ClearCancel are the exception, and take effect
// straight away.
//
// The calls which return a Result report a failure through it rather than
// throwing, whatever the work or the implementations the application supplies
// throw: running out of memory is eMemoryError with ecOutOfMemory, and
// anything else is eLogicError with ecInternalError. Needing a backend which was
// neither supplied nor built in is eLogicError with ecBackendMissing.
// Constructing one, and the calls which copy out what it holds, can still throw
// std::bad_alloc.
class Par2Verifier
{
public:
  // basepath is the directory the set's files live in, and the one a repair
  // writes to. It is the -B option of the tool. A separator is appended if it
  // is missing.
  //
  // Left empty it is taken from the first PAR2 file added. Pass "." for the
  // working directory.
  //
  // backends holds the implementations the application supplies, each of which
  // falls back to the one built in when it is left empty.
  //
  // Nothing is written anywhere, and the work is followed through an observer
  // instead.
  explicit Par2Verifier(const std::string &basepath,
                        Backends backends = Backends());

  ~Par2Verifier();

  Par2Verifier(const Par2Verifier &) = delete;
  Par2Verifier &operator=(const Par2Verifier &) = delete;

  // Notify this observer of progress and per-file results. Pass 0 to stop.
  // The observer must outlive this object.
  void SetObserver(Par2Observer *observer);

  // Read the packets of a PAR2 file and of the other PAR2 files named after
  // it, or of that file alone when volumes is false. May be called more than
  // once; a file which has already been read is skipped, and the result is
  // what the packets read so far amount to.
  //
  // The name may be that of a file or of a whole set: the volume files beside
  // it are read too, and they carry the critical packets, so naming a set
  // whose index file is absent still describes it. eFileIOError therefore
  // means the named file does not exist *and* nothing new was read. Read
  // alone, it means the file does not exist or could not be opened.
  //
  // eCancelled means a cancel stopped the reading part way through. The file
  // is not remembered, and naming it again after ClearCancel reads the rest.
  //
  // A PAR2 file which could not be read to its end is reported to OnError, and
  // what was read of it is kept. Naming it or the set again reads it again.
  //
  // Adding a file after Verify has run is allowed: the next Verify starts a
  // fresh pass over the data, so it reflects both the added file and whatever
  // is on disk at that point.
  Result AddPar2File(const std::string &parfilename, const bool volumes = true);

  // What the packets added so far describe. False until a PAR2 file with the
  // critical packets has been added.
  bool GetSetInfo(Par2SetInfo *info) const;
  bool GetFileInfo(std::vector<Par2FileInfo> *files) const;

  // The CRC32 the set records for each block of the named file, one entry per
  // block starting at block 0, and when md5s is given the MD5 it records for
  // each block too, in block order. The name is the filename field of
  // Par2FileInfo. A short last block is hashed with the zeros that pad it out
  // to the block size.
  //
  // False when the set does not describe that file, or describes it without a
  // verification packet, as it does a file it cannot recover.
  bool GetBlockChecksums(const std::string &filename,
                         std::vector<u32> *crcs,
                         std::vector<std::array<u8, 16> > *md5s = 0) const;

  // Which blocks of the named file the last verify found in that file at their
  // own offsets, one entry per block starting at block 0. The name is the
  // filename field of Par2FileInfo, and the entries line up one for one with the
  // checksums GetBlockChecksums returns and with what SetKnownBlocks takes, so
  // what this reports may be handed to another verifier, a block found as
  // kbPresent and one not found as kbUnknown. Not kbMissing, since a block
  // not found here may yet be found elsewhere in the file.
  //
  // This is what the file itself holds, not what a repair has available. A
  // block which is not here may still have been found somewhere else - in
  // another file of the set, or at a shifted offset in this one - and
  // GetVerifyResult counts those as available. Summing these will therefore
  // not always reach availableblockcount.
  //
  // A block the caller vouched for through SetKnownBlocks reads back as found,
  // since the verify made no distinction.
  //
  // After a repair which succeeded, and either read back what it wrote or only
  // had to rename files, it describes the repaired files.
  //
  // False until something has been verified, and after any other repair. False
  // too when the set does not describe that file, or describes it without a
  // verification packet as it does a file it cannot recover; when the file was
  // not there to be scanned, because it is missing or has not yet been given to
  // VerifyFile; and when no block of it was found at its own offset but blocks
  // were found in it elsewhere. A file in which nothing usable was found reads
  // back with every entry false.
  bool GetFoundBlocks(const std::string &filename,
                      std::vector<bool> *blocks) const;

  // Accept the caller's word on the blocks of the named file, so that what it
  // already knows is not read and hashed again. The name is the one the set
  // records, which is the filename field of Par2FileInfo and is the same on
  // every system, and blocks must have one entry per block of that file.
  //
  // A block kbPresent is intact at its expected offset and is taken without
  // being read. A block kbMissing is neither read nor looked for, so a repair
  // rebuilds it. A block kbUnknown is looked for in the file as usual. Every
  // block kbPresent means the file is intact and it is never read, and every
  // block kbMissing that it holds nothing usable and it is not read either. An
  // empty vector forgets what was said about the file.
  //
  // False when the set is already known and does not describe a file of that
  // name, or describes it with a different number of blocks, in which case
  // nothing is remembered. Before a PAR2 file has been added there is nothing
  // to check the name against and it is taken as given.
  //
  // The blocks are trusted without being verified. A block said to be present
  // which is not intact goes unnoticed when nothing is repaired. Otherwise it
  // produces incorrect output, which the read-back after the repair finds as
  // eRepairFailed (see Repair); with verifyafter off nothing does. One said to
  // be missing which is intact costs a recovery block to rebuild. A repair
  // forgets everything said here, since the files it describes may be
  // rewritten.
  bool SetKnownBlocks(const std::string &filename, const std::vector<KnownBlock> &blocks);

  // What SetKnownBlocks has been told and not since forgotten, by the name it
  // was given.
  std::map<std::string, std::vector<KnownBlock> > GetKnownBlocks(void) const;

  // Tell the repair which bytes of the named file are damaged, so that a block
  // damaged only in part costs a recovery block only where its damage lies.
  // The name is the one the set records, as for SetKnownBlocks.
  //
  // A block the verify does not find, and which a range touches, is rebuilt
  // only within its ranges, and is read like a block that was found everywhere
  // else. A repair then needs as many recovery blocks as the most blocks
  // damaged at any one offset within a block, rather than one for every
  // damaged block. Ranges are rounded out to whole 16 bit words and clipped to
  // the length of the file. A block which is found ignores its ranges, and one
  // not found which no range touches is rebuilt whole.
  //
  // Only the damaged ranges are written, so this applies only to a file
  // repaired in place, as one held in storage always is. For any other file
  // while in-place repair is off, for a file which cannot be repaired in place,
  // and while data skipping is on, the blocks the ranges touch are rebuilt
  // whole, as they would be without them. Where the ranges cut the blocks into
  // many regions, neighbouring regions are joined while the recovery blocks
  // held allow it, and a joined region also rebuilds the bytes between its
  // parts, writing them as they were.
  //
  // An empty vector forgets what was said about the file. False when the set
  // is already known and does not describe a file of that name, in which case
  // nothing is remembered. Before a PAR2 file has been added there is nothing
  // to check the name against and it is taken as given.
  //
  // Verify and GetVerifyResult still count each damaged block in
  // missingblockcount, and give the most blocks damaged at any one offset as
  // recoveryblocksneeded, which is known before any recovery block is held.
  // Repair returns eRepairNotPossible, having written nothing, when a region
  // needs more recovery blocks than there are, which can be more than
  // recoveryblocksneeded only when a file it counted as repaired in place
  // turns out not to be, as when it cannot be opened for writing.
  //
  // The ranges are trusted without being verified, as the blocks given to
  // SetKnownBlocks are. They may say more is damaged than is, which only
  // rebuilds those bytes as they were, but must not say less. Damage no range
  // names, in a block a range touches, is read as if it were intact, so it
  // stays in the file, and the blocks rebuilt at the same offsets within a
  // block come out wrong there, those bytes that ranges said were damaged and
  // were not included. A repair which reads
  // back what it wrote, as Repair does by default, finds this and returns
  // eRepairFailed; with verifyafter off nothing does. The caller can then
  // check each block against the MD5 GetBlockChecksums gives, and repair again
  // with those which do not match left kbUnknown and without their ranges. A
  // caller able to check the bytes it holds before reporting ranges, as a
  // downloader can each article against its own CRC32, avoids this.
  //
  // A repair forgets everything said here, other than one found not possible.
  bool SetDamagedRanges(const std::string &filename, const std::vector<Par2ByteRange> &ranges);

  // What SetDamagedRanges has been told and not since forgotten, by the name it
  // was given.
  std::map<std::string, std::vector<Par2ByteRange> > GetDamagedRanges(void) const;

  // Memory in bytes that the work may use for its buffers, the -m option, which
  // the command line takes in megabytes. Zero selects the default, an eighth of
  // the physical memory or of what a container or cgroup allows of it, and no
  // less than 256MB where there is more. Anything below 1MB is taken as 1MB, the
  // least the command line allows. It is read by the next AddPar2File, Verify,
  // VerifyFile or Repair.
  void SetMemoryLimit(const size_t memorylimit);

  // Look for blocks which are not where the set says they should be, the -N
  // option, with leaway the distance either side to search, the -S option.
  // Zero leaway selects the default. Applies to Verify and to VerifyFile.
  void SetDataSkipping(const bool enabled, const u64 leaway = 0);

  // Hash the whole of each file as well as its blocks, the --full-hash option.
  // Applies to Verify and to VerifyFile.
  void SetFullHash(const bool enabled);

  // Look among the extra files only for the set's files whole under another
  // name, the -O option: the scan of an extra file stops at the first data
  // which is not the next block of one of them, keeping the blocks it found
  // before that, and a repair uses those as it would any others. Applies to
  // Verify.
  void SetRenameOnly(const bool enabled);

  // Write the rebuilt blocks of a damaged file back into it, the -i option,
  // rather than writing a new copy. A file which cannot be repaired that way is
  // written as a new copy, with wcNotRepairedInPlace saying why, as is every
  // file while data skipping is on. A file held in storage is repaired in
  // place whatever this says. Applies to Repair, and to the
  // recoveryblocksneeded GetVerifyResult gives.
  void SetInPlaceRepair(const bool enabled);

  // How much detail of the work the observer is given through OnDetail. None
  // is given unless this asks for it, and nothing is spent putting into words
  // a detail which is not wanted.
  void SetVerbosity(const Verbosity verbosity);

  // Threads for the main processing and for hashing files in parallel, the -t
  // and -T options. Either left zero stays at the default. They are read by
  // the next AddPar2File, Verify, VerifyFile or Repair. AddPar2File reads that
  // many of the volumes at once.
  void SetThreadCounts(const u32 nthreads, const u32 filethreads);

  // Check the files described by the set against the data on disk. Returns
  // eSuccess if they are all intact, eRepairPossible if they are not but
  // enough recovery data is available, or eRepairNotPossible if it is not.
  //
  // May be called more than once; each call is a fresh pass. Repair works on
  // the results of the Verify that preceded it, so call them in that order.
  //
  // A Verify or VerifyFile after a Repair, and an AddPar2File which changes the
  // shape of a set already scanned, read the PAR2 files added so far again, so
  // they must still be where they were.
  Result Verify(const std::vector<std::string> &extrafiles = {});

  // Scan one file that has become available, matching it against the set the
  // way a Verify would, without reading anything else. Use it to feed files in
  // as they arrive rather than waiting for all of them.
  //
  // Safe to call again for the same file: whatever an earlier scan found for it
  // is discarded first, so a file which was incomplete when it was first
  // scanned can be scanned again once it is finished. Blocks another file
  // supplied are left alone.
  //
  // The name is a path on this system, relative to the working directory unless
  // it is absolute, as the localfilename field of Par2FileInfo gives it. It may
  // be a file the set describes or one it does not; an unrecognised file is
  // matched by content, as an extra file is.
  //
  // Returns what Verify would return for the set as it stands, so a file which
  // has not been scanned yet still counts as missing. A later Verify replaces
  // everything the individual scans found, and after a Repair they start again
  // from nothing.
  //
  // May be called before any PAR2 file has been added: the result is then
  // eInsufficientCriticalData, and the file is scanned once one arrives.
  Result VerifyFile(const std::string &filename);

  // The numbers behind the last Verify, except that recoveryblockcount counts
  // every recovery block added so far, from PAR2 files added since included,
  // and recoveryblocksneeded follows the damaged ranges and in-place repair as
  // they stand now. A repair is possible when recoveryblockcount is at least
  // recoveryblocksneeded, and needs recoveryblocksneeded - recoveryblockcount
  // more blocks when it is not, so once another volume has been added this says
  // whether a repair has become possible without the data files being read
  // again. False until something has been verified.
  bool GetVerifyResult(Par2VerifyResult *result) const;

  // The damaged files a repair renamed out of the way, which is what par2's
  // own purge option deletes. An application tidying up after a repair can
  // delete or keep them as it prefers.
  //
  // Only files par2 renamed itself are listed: a damaged target, and a damaged
  // copy the verify found under another name the set gives the file, such as
  // its description packet's name. A file the application supplied as an extra
  // file is never included, even if its blocks were used, because the
  // application knows what it supplied and may still want it.
  //
  // Emptied by the next Verify, and by an AddPar2File which changes the shape
  // of the set.
  std::vector<std::string> GetBackupFiles(void) const;

  // The files a verify found under a name other than the one the set records,
  // as the name each was found under paired with the name it belongs under.
  // Extra files the application supplied are included.
  //
  // Reads the same before and after Repair, and is emptied by the next Verify.
  // Both names are absolute.
  std::vector<std::pair<std::string, std::string> > GetRenamedFiles(void) const;

  // Rebuild whatever Verify found to be missing or damaged.
  //
  // Returns eLogicError with ecNotVerified if nothing has been verified yet or
  // since the last Repair, and eRepairNotPossible if the recovery blocks added
  // so far are too few to rebuild what is missing, or with ecRecoveryUnsolvable
  // if they cannot rebuild it.
  //
  // Any recovery blocks beyond the number missing stand in for those which
  // cannot rebuild a particular combination of missing blocks, so adding more
  // PAR2 files and verifying again may allow a repair which failed with
  // ecRecoveryUnsolvable.
  //
  // A file which already exists, on disk or in storage, but which VerifyFile
  // never scanned is not written over: the repair fails with eFileIOError and
  // ecNotVerified, naming it.
  //
  // A file held in storage is only ever written in place, through its
  // StorageFile, and one that does not exist is made with Storage::Create. It
  // is never backed up, renamed or deleted, and a failed repair leaves it with
  // whatever was written. One which cannot be repaired in place, because its
  // size differs from the set's, it holds blocks another file needs or its own
  // out of place, or its blocks are intact but its hash does not match, fails
  // the repair with eRepairNotPossible and ecNotRepairableInPlace before
  // anything is written.
  //
  // A complete copy of a file found under another name is renamed into place
  // when it is inside the base path. One outside the base path, or one which
  // cannot be renamed, is copied into place instead and left where it is.
  //
  // verifyafter reads back and hashes everything that was rebuilt, and is
  // what turns a repair that did not work into eRepairFailed. With it off the
  // result is eSuccess unless something went wrong along the way, and
  // GetVerifyResult still describes the state before the repair, except that
  // the files renamed into place are counted as complete.
  //
  // When blocks were vouched for through SetKnownBlocks, or damage reported
  // through SetDamagedRanges, eRepairFailed most likely means that something
  // said there was wrong. Both are forgotten by the repair. Verifying again
  // and repairing works from what the files hold. Alternatively, check each
  // block against the MD5 GetBlockChecksums gives, vouch again for those which
  // match, and leave the rest kbUnknown without their ranges.
  Result Repair(const bool verifyafter = true);

  // Why the last call failed, refining the Result it returned. See ErrorCode
  // for which Results carry one.
  //
  // Describes only the last AddPar2File, Verify, VerifyFile or Repair, and the
  // first thing that went wrong during it. An observer's OnError sees every
  // one of them as it happens, which is what a parallel scan needs.
  bool GetLastError(Par2Error *error) const;

  // Ask the work in progress to stop, from any thread. Verify or Repair then
  // returns eCancelled, having removed any partly written files, apart from
  // those being repaired in place and those held in storage, which are kept as
  // they are. A repair which has already written every block keeps the files
  // it rebuilt, unchecked. The request stays in force until ClearCancel.
  void Cancel(void);
  void ClearCancel(void);

private:
  class Impl;
  struct State;

  Result DoAddPar2File(const std::string &parfilename, const bool volumes);
  Result DoVerify(const std::vector<std::string> &extrafiles);
  Result DoVerifyFile(const std::string &filename);
  Result DoRepair(const bool verifyafter);

  void Restart(void);
  void TakeLastError(const Result result);
  void RecordLastError(const ErrorCode code, const std::string &message);

  std::unique_ptr<State> state;
  std::unique_ptr<Impl> impl;
};


// Creates a PAR2 set from an application, with progress, cancellation and the
// implementations the application supplies.
//
// A create never writes over an existing file: if any file of the set it
// would write is already there, it fails with eFileIOError. A cancel, or a
// failure before the set is complete, deletes the recovery files that create
// had made, and nothing else.
//
// Create reports a failure through the Result it returns rather than throwing,
// as the calls of Par2Verifier do, and its calls take turns when it is called
// from several threads at once, as theirs do.
class Par2Creator
{
public:
  // basepath is what the names recorded in the set are relative to. Left empty
  // it is taken from the directory of the name passed to each Create.
  //
  // backends holds the implementations the application supplies, each of which
  // falls back to the one built in when it is left empty.
  //
  // Nothing is written anywhere, and the work is followed through an observer
  // instead.
  explicit Par2Creator(const std::string &basepath,
                       Backends backends = Backends());
  ~Par2Creator();

  Par2Creator(const Par2Creator &) = delete;
  Par2Creator &operator=(const Par2Creator &) = delete;

  // Notify this observer of progress and per-file results. Pass 0 to stop.
  // The observer must outlive this object.
  void SetObserver(Par2Observer *observer);

  // The files the set will describe and be able to recover, in place of any
  // given before. Setting them reads nothing: anything wrong with one is
  // reported by Create.
  void SetSourceFiles(const std::vector<std::string> &filenames);

  // The size of each block, which must be a multiple of 4, or how many blocks
  // the files should come to, the -s and -b options. Whichever was set last is
  // used, and one of them is required. A count is turned into the block size
  // which divides the files into that many blocks, or as near as a multiple
  // of 4 allows, and must be at least the number of files.
  void SetBlockSize(const u64 blocksize);
  void SetSourceBlockCount(const u32 blockcount);

  // How many recovery blocks to compute, or what percentage of the source
  // blocks they should come to, the -c and -r options. Whichever was set last
  // is used. Zero blocks creates a set which describes the files without being
  // able to repair any of them, and a percentage comes to at least one block.
  void SetRecoveryBlockCount(const u32 recoveryblockcount);
  void SetRedundancy(const u32 percent);

  // How those blocks are spread over the recovery files. recoveryfilecount is
  // read by scVariable and scUniform, where zero lets the library choose, and
  // ignored by scLimited.
  void SetRecoveryFileScheme(const Scheme scheme, const u32 recoveryfilecount = 0);

  // The exponent the first recovery block is computed with, for creating a set
  // which extends another. With the recovery block count it must come to less
  // than 65536, or Create fails with eInvalidCommandLineArguments.
  void SetFirstRecoveryBlock(const u32 firstblock);

  // How much memory the work may use. Zero leaves it at the default, an eighth
  // of the physical memory or of what a container or cgroup allows of it, and no
  // less than 256MB where there is more. Anything below 1MB is taken as 1MB, the
  // least the command line allows.
  void SetMemoryLimit(const size_t memorylimit);

  // The -t and -T equivalents. Either left zero stays at the default.
  void SetThreadCounts(const u32 nthreads, const u32 filethreads);

  // How much detail of the work the observer is given through OnDetail. None
  // is given unless this asks for it, and nothing is spent putting into words
  // a detail which is not wanted.
  void SetVerbosity(const Verbosity verbosity);

  // Create the set, writing parfilename and the volume files beside it. A
  // trailing ".par2" is optional: the volume files are named after the set
  // rather than after its index file, so "set" and "set.par2" mean the same.
  //
  // May be called more than once, with the settings changed in between, and
  // each call writes a whole set of its own.
  //
  // Every source file must be inside the basepath. One which is not fails the
  // create with eInvalidCommandLineArguments and ecInvalidSetting, naming the
  // file, before anything is read or written.
  //
  // Empty files and a file named twice are left out, and a create left with
  // no files fails with eInvalidCommandLineArguments.
  Result Create(const std::string &parfilename);

  // Ask the work in progress to stop, from any thread. Create then returns
  // eCancelled, leaving no PAR2 file behind: every recovery file it had
  // created, the index file included, is deleted. The source files are only
  // read, never written. The request stays in force until ClearCancel.
  void Cancel(void);
  void ClearCancel(void);

  // Why the last call failed, refining the Result it returned. See ErrorCode
  // for which Results carry one.
  bool GetLastError(Par2Error *error) const;

private:
  class Impl;
  struct State;

  Result DoCreate(const std::string &parfilename);

  void Restart(void);
  void TakeLastError(const Result result);

  std::unique_ptr<State> state;
  std::unique_ptr<Impl> impl;
};

} // namespace par2

#endif // PAR2_LIBPAR2_H
