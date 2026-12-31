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

namespace par2
{

#ifdef _MSC_VER
#ifdef _DEBUG
#undef THIS_FILE
static char THIS_FILE[]=__FILE__;
#define new DEBUG_NEW
#endif
#endif

Par2CreatorSourceFile::Par2CreatorSourceFile(void)
{
  descriptionpacket = 0;
  verificationpacket = 0;
  unicodefilenamepacket = 0;
  diskfile = 0;
  filesize = 0;
  //diskfilename;
  //parfilename;
  blockcount = 0;
  opened = false;
}

Par2CreatorSourceFile::~Par2CreatorSourceFile(void)
{
  delete descriptionpacket;
  delete verificationpacket;
  delete unicodefilenamepacket;
  delete diskfile;
}

// Create the packets which describe the file, whose length is known before it is
// read. What depends on the data is filled in later.
void Par2CreatorSourceFile::CreatePackets(const std::string &extrafile, u64 extrafilesize, u64 blocksize, const std::string &basepath, const ErrorLog *errorlog)
{
  // Get the filename and filesize
  diskfilename = extrafile;
  filesize = extrafilesize;

  // Work out how many blocks the file will be sliced into
  blockcount = (u32)((filesize + blocksize-1) / blocksize);

  // Determine what filename to record in the PAR2 files
  parfilename = diskfilename;
  parfilename.erase(0, basepath.length());
  parfilename = DescriptionPacket::TranslateFilenameFromLocalToPar2(parfilename, errorlog);

  // Create the Description and Verification packets
  descriptionpacket = new DescriptionPacket;
  descriptionpacket->Create(parfilename, filesize);

  verificationpacket = new VerificationPacket;
  verificationpacket->Create(blockcount);

  // A name which is not plain ASCII is given in UTF-16 too
  if (std::any_of(parfilename.begin(), parfilename.end(), [](char ch) { return (unsigned char)ch >= 0x80; }))
  {
    unicodefilenamepacket = new UnicodeFilenamePacket;
    if (!unicodefilenamepacket->Create(parfilename))
    {
      delete unicodefilenamepacket;
      unicodefilenamepacket = 0;
    }
  }
}

// Open the source file, compute the MD5 Hash of the whole file and the first
// 16k of the file, and then compute the FileId and store the results
// in a file description packet and a file verification packet.

bool Par2CreatorSourceFile::Open(const std::string &extrafile, u64 blocksize, bool deferhashcomputation, bool wholeblocks, const std::string &basepath, ProgressMeter<u64> &progress, const Backends &backends, const std::atomic<bool> *cancelled, ErrorLog *errorlog)
{
  CreatePackets(extrafile, DiskFile::GetFileSize(extrafile), blocksize, basepath, errorlog);

  // Create the diskfile object
  diskfile  = new DiskFile(errorlog);

  // Open the source file
  if (!diskfile->Open(diskfilename, filesize))
    return false;

  opened = true;

  // Do we want to defer the computation of the full file hash, and
  // the block crc and hashes. This is only permitted if there
  // is sufficient memory available to create all recovery blocks
  // in one pass of the source files (i.e. chunksize == blocksize)
  if (deferhashcomputation)
  {
    // Initialise a buffer to read the first 16k of the source file
    size_t buffersize = 16 * 1024;
    if (buffersize > filesize)
      buffersize = (size_t)filesize;
    char *buffer = new char[buffersize];

    // Read the data from the file
    if (!diskfile->Read(0, buffer, buffersize))
    {
      diskfile->Close();
      delete [] buffer;
      return false;
    }

    std::unique_ptr<MD5Stream> md5 = NewMD5Stream(backends);

    // Compute the hash of the data read from the file
    MD5Hash hash = MD5Of(*md5, buffer, buffersize);
    delete [] buffer;

    // Store the hash in the descriptionpacket and compute the file id
    descriptionpacket->Hash16k(hash);

    // Compute the fileid and store it in the verification packet.
    StoreFileId(*md5);

    // Allocate a hasher for the block and file hashes computed
    // during the recovery data generation phase
    if (!CreateHasher(blocksize, backends, errorlog))
    {
      diskfile->Close();
      return false;
    }
  }
  else if (wholeblocks)
  {
    if (!HashWholeBlocks(blocksize, progress, backends, cancelled, errorlog))
    {
      diskfile->Close();
      return false;
    }

    // Compute the fileid and store it in the verification packet.
    StoreFileId(*NewMD5Stream(backends));
  }
  else
  {
    // Initialise a buffer to read the source file
    size_t buffersize = 1024*1024;
    if (buffersize > std::min(blocksize,filesize))
      buffersize = (size_t)std::min(blocksize,filesize);
    char *buffer = new char[buffersize];

    // Get ready to start reading source file to compute the hashes and crcs
    u64 offset = 0;
    u32 blocknumber = 0;
    u64 need = blocksize;

    FileHasher                 filehasher(backends);
    std::unique_ptr<MD5Stream> blockmd5 = NewMD5Stream(backends);
    u32                        blockcrc = 0;

    // Whilst we have not reached the end of the file
    while (offset < filesize)
    {
      if (cancelled && cancelled->load(std::memory_order_relaxed))
      {
        diskfile->Close();
        delete [] buffer;
        return false;
      }

      // Work out how much we can read
      size_t want = (size_t)std::min(filesize-offset, (u64)buffersize);

      // Read some data from the file into the buffer
      if (!diskfile->Read(offset, buffer, want))
      {
        diskfile->Close();
        delete [] buffer;
        return false;
      }

      filehasher.Update(offset, buffer, want);

      // Get ready to update block hashes and crcs
      u32 used = 0;

      // Whilst we have not used all of the data we just read
      while (used < want)
      {
        // How much of it can we use for the current block
        u32 use = (u32)std::min(need, (u64)(want-used));

        blockcrc = ~0 ^ CRCUpdateBlock(~0 ^ blockcrc, use, &buffer[used]);
        blockmd5->Update(&buffer[used], use);

        used += use;
        need -= use;

        // Have we finished the current block
        if (need == 0)
        {
          MD5Hash blockhash = FinalMD5(*blockmd5);

          // Store the block hash and block crc in the file verification packet.
          verificationpacket->SetBlockHashAndCRC(blocknumber, blockhash, blockcrc);

          blocknumber++;

          // More blocks
          if (blocknumber < blockcount)
          {
            need = blocksize;

            blockmd5->Reset();
            blockcrc = 0;
          }
        }
      }

      progress.Add(want);

      offset += want;
    }

    // Did we finish the last block
    if (need > 0)
    {
      blockcrc = ~0 ^ CRCUpdateBlock(~0 ^ blockcrc, (size_t)need);
      UpdateZeros(*blockmd5, (size_t)need);

      MD5Hash blockhash = FinalMD5(*blockmd5);

      // Store the block hash and block crc in the file verification packet.
      verificationpacket->SetBlockHashAndCRC(blocknumber, blockhash, blockcrc);

      blocknumber++;
    }

    // Store the file hashes in the file description packet.
    MD5Hash hashfull;
    MD5Hash hash16k;
    filehasher.GetHashes(filesize, hashfull, hash16k);

    descriptionpacket->HashFull(hashfull);
    descriptionpacket->Hash16k(hash16k);

    delete [] buffer;

    // Compute the fileid and store it in the verification packet.
    StoreFileId(*blockmd5);
  }

  return true;
}

void Par2CreatorSourceFile::StoreFileId(MD5Stream &md5)
{
  descriptionpacket->ComputeFileId(md5);
  verificationpacket->FileId(descriptionpacket->FileId());
  if (unicodefilenamepacket)
    unicodefilenamepacket->FileId(descriptionpacket->FileId());
}

bool Par2CreatorSourceFile::CreateHasher(u64 blocksize, const Backends &backends, ErrorLog *errorlog)
{
  hasher = NewHasher(backends);

  if (hasher && hasher->Init(filesize, (size_t)blocksize, true))
    return true;

  if (errorlog)
    errorlog->Record(ecFileReadFailed, "The hasher the application supplied could not take the file on", diskfilename);
  return false;
}

bool Par2CreatorSourceFile::HashWholeBlocks(u64 blocksize, ProgressMeter<u64> &progress, const Backends &backends, const std::atomic<bool> *cancelled, ErrorLog *errorlog)
{
  if (!CreateHasher(blocksize, backends, errorlog))
    return false;

  const std::unique_ptr<u8[]> buffer(new u8[(size_t)blocksize]);

  for (u32 blocknumber=0; blocknumber<blockcount; blocknumber++)
  {
    if (cancelled && cancelled->load(std::memory_order_relaxed))
      return false;

    const u64 offset = blocknumber * blocksize;
    const size_t want = (size_t)std::min(filesize-offset, blocksize);

    if (!diskfile->Read(offset, buffer.get(), want))
      return false;

    // The last block is hashed padded out to its full length
    memset(&buffer[want], 0, (size_t)blocksize - want);

    UpdateHashes(blocknumber, buffer.get(), (size_t)blocksize);

    progress.Add(want);
  }

  descriptionpacket->Hash16k(FinishHashes());
  hasher.reset();

  return true;
}

void Par2CreatorSourceFile::Close(void)
{
  diskfile->Close();
}


void Par2CreatorSourceFile::RecordCriticalPackets(std::list<CriticalPacket*> &criticalpackets)
{
  // Add the file description packet and file verification packet to
  // the critical packet list.
  criticalpackets.push_back(descriptionpacket);
  criticalpackets.push_back(verificationpacket);
  if (unicodefilenamepacket)
    criticalpackets.push_back(unicodefilenamepacket);
}

bool Par2CreatorSourceFile::CompareLess(const Par2CreatorSourceFile* const &left, const Par2CreatorSourceFile* const &right)
{
  // Sort source files based on fileid
  return left->descriptionpacket->FileId() < right->descriptionpacket->FileId();
}

const MD5Hash& Par2CreatorSourceFile::FileId(void) const
{
  // Get the file id hash
  return descriptionpacket->FileId();
}

void Par2CreatorSourceFile::InitialiseSourceBlocks(std::vector<DataBlock>::iterator &sourceblock, u64 blocksize)
{
  for (u32 blocknum=0; blocknum<blockcount; blocknum++)
  {
    // Configure each source block to an appropriate offset and length within the source file.
    sourceblock->SetLocation(diskfile,                                       // file
                             blocknum * blocksize);                          // offset
    sourceblock->SetLength(std::min(blocksize, filesize - (u64)blocknum * blocksize)); // length
    sourceblock++;
  }
}

void Par2CreatorSourceFile::UpdateHashes(u32 blocknumber, const void *buffer, size_t length)
{
  assert(hasher);

  // The block is hashed padded out to its full length, the file only as far
  // as its end
  const u64 len = filesize - (u64) blocknumber * (u64) length;
  const size_t filelength = (u64)length > len ? (size_t)len : length;

  hasher->SubmitBlocks(buffer, 1, filelength);

  u8 result[20];
  hasher->CollectBlocks(result, 1);

  MD5Hash blockhash;
  memcpy(blockhash.hash, result, 16);

  const u32 blockcrc = (u32)result[16] | ((u32)result[17] << 8)
                     | ((u32)result[18] << 16) | ((u32)result[19] << 24);

  // Store the results in the verification packet
  verificationpacket->SetBlockHashAndCRC(blocknumber, blockhash, blockcrc);
}

MD5Hash Par2CreatorSourceFile::FinishHashes(void)
{
  assert(hasher);

  MD5Hash hashfull;
  MD5Hash hash16k;
  hasher->EndFile(hashfull.hash, hash16k.hash);

  // Store the full hash in the description packet
  descriptionpacket->HashFull(hashfull);

  return hash16k;
}

} // namespace par2
