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

#ifndef __PAR2REPAIRERSOURCEFILE_H__
#define __PAR2REPAIRERSOURCEFILE_H__

namespace par2
{

enum MatchType
{
  eNoMatch = 0,
  ePartialMatch,
  eFullMatch
};

// The Par2RepairerSourceFile object is used during verification and repair
// to record details about a particular source file and the data blocks
// for that file.

class Par2RepairerSourceFile
{
public:
  // Construct the object and set the description and verification packets
  Par2RepairerSourceFile(DescriptionPacket  *descriptionpacket,
                         VerificationPacket *verificationpacket);
  ~Par2RepairerSourceFile(void);

  // Get/Set the description packet
  DescriptionPacket* GetDescriptionPacket(void) const {return descriptionpacket;}
  void SetDescriptionPacket(DescriptionPacket *descriptionpacket);

  // Get/Set the verification packet
  VerificationPacket* GetVerificationPacket(void) const {return verificationpacket;}
  void SetVerificationPacket(VerificationPacket *verificationpacket);

  // Get/Set the unicode filename packet
  UnicodeFilenamePacket* GetUnicodeFilenamePacket(void) const {return unicodefilenamepacket;}
  void SetUnicodeFilenamePacket(UnicodeFilenamePacket *unicodefilenamepacket);

  // The name the set gives the file: the one in its unicode filename packet
  // when it has one which holds UTF-16, otherwise the one in its description
  // packet
  std::string FileName(void) const;

  // Record the details as to which data blocks belong to this source
  // file and set the length of each allocated block correctly.
  void SetBlocks(u32 _blocknumber,
                 u32 _blockcount,
                 std::vector<DataBlock>::iterator _sourceblocks,
                 std::vector<DataBlock>::iterator _targetblocks,
                 u64 blocksize);

  // Determine the block count from the file size and block size.
  bool SetBlockCount(u64 blocksize);

  // Set/Get which DiskFile will contain the final repaired version of the file
  void SetTargetFile(DiskFile *diskfile);
  DiskFile* GetTargetFile(void) const;

  // Set/Get whether or not the target file actually exists
  void SetTargetExists(bool exists);
  bool GetTargetExists(void) const;

  // Set/Get which DiskFile contains a full undamaged version of the source file
  void SetCompleteFile(DiskFile *diskfile);
  DiskFile* GetCompleteFile(void) const;

  // Whether the target file is the full undamaged version
  bool IsComplete(void) const {return completefile != 0 && completefile == targetfile;}

  // Compute/Get the filename for the final repaired version of the file
  void ComputeTargetFileName(const std::string &path, FilenameMatcher &matcher, const ErrorLog *errorlog = 0);
  std::string TargetFileName(void) const;

  // Where else the file may be on disk: under the name in its description
  // packet, or another spelling of either name
  const std::vector<std::string>& OtherFileNames(void) const {return otherfilenames;}

  // Get the number of blocks that the file uses
  u32 BlockCount(void) const {return blockcount;}

  // Get the relative block number of the first block in the file
  u32 FirstBlockNumber(void) const {return firstblocknumber;}

  // Get the first source DataBlock for the file
  std::vector<DataBlock>::iterator SourceBlocks(void) const {return sourceblocks;}

  // The number of the file's source blocks that have been found
  u32 BlocksFound(void) const;

  // Get the first target DataBlock for the file
  std::vector<DataBlock>::iterator TargetBlocks(void) const {return targetblocks;}

  // Set/Get whether the application's storage holds the file
  void SetStored(bool _stored) {stored = _stored;}
  bool IsStored(void) const {return stored;}

  // Whether diskfile can be a complete version of the file: the target file
  // can, and any other when neither it nor the file is held in storage
  bool CanBeCompletedBy(const DiskFile *diskfile) const
    {return diskfile == targetfile || (!stored && !diskfile->IsStored());}

  // Set/Get "filesize on disk" needed for mt progress line
  void SetDiskFileSize();
  u64 DiskFileSize(void) const {return diskfilesize;}

protected:
  DescriptionPacket           *descriptionpacket;   // The file description packet
  VerificationPacket          *verificationpacket;  // The file verification packet
  UnicodeFilenamePacket       *unicodefilenamepacket; // The unicode filename packet

  u32                          blockcount;          // The number of DataBlocks in the file
  u32                          firstblocknumber;    // The block number of the first DataBlock

  std::vector<DataBlock>::iterator  sourceblocks;        // The first source DataBlock
  std::vector<DataBlock>::iterator  targetblocks;        // The first target DataBlock

  bool                         targetexists;        // Whether the target file exists
  DiskFile                    *targetfile;          // The final version of the file
  std::atomic<DiskFile*>       completefile;        // A complete version of the file, set by one
                                                    // scan while others read it

  std::string                  targetfilename;      // The filename of the target file
  std::vector<std::string>     otherfilenames;      // Where else the file may be on disk
  u64                          diskfilesize;        // The filesize of sourcefile on disk
  bool                         stored;              // Whether a storage holds the file
};

} // namespace par2

#endif // __PAR2REPAIRERSOURCEFILE_H__
