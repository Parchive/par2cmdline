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

#ifndef __SEARCHCHUNKS_H__
#define __SEARCHCHUNKS_H__

namespace par2
{

// A window whose crc and hash some block has
struct SearchCandidate
{
  u64     offset;
  u32     crc;
  MD5Hash hash;
};

// How many candidates the search of length bytes collects before the rest is
// collected again from where they stop
inline size_t SearchCandidateRoom(u64 length, u64 blocksize)
{
  return (size_t)(length / blocksize + 1024);
}

// Where a search of the window offsets in [start, end) is cut into chunks that
// threads search on their own: at most maxchunks chunks of equal size, each at
// least four blocks and 4 MiB long, and no more than fit in memory bytes with
// room for two blocks and the candidates of each. Returns the first offset of
// each chunk followed by end.
inline std::vector<u64> PlanSearchChunks(u64 start, u64 end, u64 blocksize, u32 maxchunks, u64 memory)
{
  const u64 minchunk = std::max<u64>(4 * blocksize, (u64)4 << 20);
  const u64 length = end - start;
  u64 count = std::max<u64>(1, std::min<u64>(maxchunks, length / minchunk));

  while (count > 1)
  {
    const u64 longest = (length + count - 1) / count;
    const u64 chunkmemory = 2 * blocksize + SearchCandidateRoom(longest, blocksize) * sizeof(SearchCandidate);
    if (count * chunkmemory <= memory)
      break;

    --count;
  }

  std::vector<u64> bounds;
  bounds.reserve((size_t)count + 1);
  for (u64 chunk = 0; chunk < count; ++chunk)
    bounds.push_back(start + length / count * chunk + length % count * chunk / count);
  bounds.push_back(end);

  return bounds;
}

// The window offsets in [start, end) of a search, of which the candidates are
// every one some block may be at below reached
struct SearchChunk
{
  u64 start;
  u64 end;
  u64 reached;
  std::vector<SearchCandidate> candidates;
};

// The window at offset, given by the candidate there if there is one, and
// otherwise read through the checksummer when it is first asked for
class SearchWindow
{
public:
  SearchWindow(FileCheckSummer &_checksummer, u64 _blocksize, u64 _filesize, u64 _offset,
               const SearchCandidate *_candidate)
  : checksummer(_checksummer)
  , blocksize(_blocksize)
  , filesize(_filesize)
  , offset(_offset)
  , candidate(_candidate)
  , started(false)
  , failed(false)
  {
  }

  u32 Checksum(void) {return candidate ? candidate->crc : Read().Checksum();}
  MD5Hash Hash(void) {return candidate ? candidate->hash : Read().Hash();}
  u32 ShortChecksum(u64 blocklength) {return Read().ShortChecksum(blocklength);}
  MD5Hash ShortHash(u64 blocklength) {return Read().ShortHash(blocklength);}

  u64 BlockLength(void) const {return std::min(blocksize, filesize - offset);}
  bool ShortBlock(void) const {return BlockLength() < blocksize;}
  u64 Offset(void) const {return offset;}
  const DiskFile* GetDiskFile(void) const {return checksummer.GetDiskFile();}

  // Whether reading the window failed
  bool Failed(void) const {return failed;}

private:
  FileCheckSummer& Read(void)
  {
    if (!started)
    {
      started = true;
      failed = !checksummer.Start(offset);
    }

    return checksummer;
  }

  FileCheckSummer       &checksummer;
  const u64              blocksize;
  const u64              filesize;
  const u64              offset;
  const SearchCandidate *candidate;
  bool                   started;
  bool                   failed;
};

} // namespace par2

#endif // __SEARCHCHUNKS_H__
