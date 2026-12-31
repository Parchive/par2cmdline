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

#ifndef __PAR2CREATORSOURCEFILE_H__
#define __PAR2CREATORSOURCEFILE_H__

namespace par2
{

class DescriptionPacket;
class VerificationPacket;
class UnicodeFilenamePacket;
class DiskFile;

// The Par2CreatorSourceFile contains the file verification and file description
// packet for one source file.

class Par2CreatorSourceFile
{
private:
  // Don't permit copying or assignment
  Par2CreatorSourceFile(const Par2CreatorSourceFile &other);
  Par2CreatorSourceFile& operator=(const Par2CreatorSourceFile &other);

public:
  Par2CreatorSourceFile(void);
  ~Par2CreatorSourceFile(void);

  // Create the packets which describe the file, without the hashes of its data.
  void CreatePackets(const std::string &extrafile, u64 extrafilesize, u64 blocksize, const std::string &basepath, const ErrorLog *errorlog = 0);

  // Open the source file and compute the Hashes and CRCs.
  // wholeblocks says there is memory to read a block at a time, so that the
  // hasher can take them. It makes no difference when deferhashcomputation is set.
  // cancelled asks the read to stop part way through a large file, which is
  // the only way a create of one big file can be stopped while it is hashed.
  // errorlog records why the file could not be read.
  bool Open(const std::string &extrafile, u64 blocksize, bool deferhashcomputation, bool wholeblocks, const std::string &basepath, ProgressMeter<u64> &progress, const Backends &backends, const std::atomic<bool> *cancelled = 0, ErrorLog *errorlog = 0);
  void Close(void);

  // Recover the file description and file verification packets
  // in the critical packet list.
  void RecordCriticalPackets(std::list<CriticalPacket*> &criticalpackets);

  // Get the file id
  const MD5Hash& FileId(void) const;

  // Sort source files based on the file id hash
  static bool CompareLess(const Par2CreatorSourceFile* const &left, const Par2CreatorSourceFile* const &right);

  // Allocate the appropriate number of source blocks to the source file
  void InitialiseSourceBlocks(std::vector<DataBlock>::iterator &sourceblock, u64 blocksize);

  // Update the file hash and the block crc and hashes
  void UpdateHashes(u32 blocknumber, const void *buffer, size_t length);

  // Finish computation of the file hash, and return that of its first 16k
  MD5Hash FinishHashes(void);

  // How many blocks does this source file use
  u32 BlockCount(void) const {return blockcount;}

  // How big the file is
  u64 FileSize(void) const {return filesize;}

  // Whether Open got the file open, though reading it may then have failed
  bool Opened(void) const {return opened;}

protected:
  // Compute the file id from the packets and store it in them
  void StoreFileId(MD5Stream &md5);

  // Build the hasher and start it on the file
  bool CreateHasher(u64 blocksize, const Backends &backends, ErrorLog *errorlog);

  // Read the file a block at a time and hash it and its blocks with the hasher
  bool HashWholeBlocks(u64 blocksize, ProgressMeter<u64> &progress, const Backends &backends, const std::atomic<bool> *cancelled, ErrorLog *errorlog);

  DescriptionPacket  *descriptionpacket;  // The file description packet.
  VerificationPacket *verificationpacket; // The file verification packet.
  UnicodeFilenamePacket *unicodefilenamepacket; // The unicode filename packet, if the name needs one.
  DiskFile           *diskfile;           // The source file

  u64    filesize;      // The size of the source file.
  std::string diskfilename;  // The filename of the source file on disk.
  std::string parfilename;   // The filename that will be recorded in the file description packet.

  u32    blockcount;    // How many blocks the file will be divided into.
  bool   opened;        // Whether Open got the file open.

  std::unique_ptr<Hasher> hasher; // Hashes the blocks of the file, and the file itself
};

} // namespace par2

#endif // __PAR2CREATORSOURCEFILE_H__
