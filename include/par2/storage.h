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

#ifndef PAR2_STORAGE_H
#define PAR2_STORAGE_H

#include <cstddef>
#include <memory>
#include <string>

#include <par2/types.h>

namespace par2
{

// One data file held by a Storage. Every call may come from any thread, and
// several at once, on one file or many.
class StorageFile
{
public:
  virtual ~StorageFile() = default;

  // The file's size. Constant for the life of the object, and the size the set
  // records for the file, including when its content is not all there yet.
  virtual u64 Size() const = 0;

  // Fill all of buffer from offset, or return false with reason set. A range
  // the file holds nothing for reads as zeros; it is not an error.
  virtual bool Read(u64 offset, void *buffer, size_t length, std::string &reason) = 0;

  // Write all of buffer at offset, or return false with reason set. Once it
  // returns true, a Read of that range returns these bytes.
  virtual bool Write(u64 offset, const void *buffer, size_t length, std::string &reason) = 0;
};

// Where an application keeps some of a set's data files. Names are the ones
// the set records, as Par2FileInfo describes them: they need not be UTF-8, and
// must not be trusted as a path. PAR2 files are always on disk.
//
// Every call may come from any thread. Holds, Open and Create may be called
// concurrently, though each is called at most once per file per verify or
// repair. An exception thrown by any of them stops the work with eLogicError
// and ecInternalError.
class Storage
{
public:
  virtual ~Storage() = default;

  // Whether this storage holds the file of that name. A file it does not hold
  // is on disk under the base path, as it would be without storage.
  virtual bool Holds(const std::string &name) = 0;

  // Open a file this storage holds. Null with reason empty when the file does
  // not exist yet; null with reason set when it could not be opened.
  virtual std::unique_ptr<StorageFile> Open(const std::string &name, std::string &reason) = 0;

  // Make a file this storage holds which does not exist yet, of that size. Only
  // asked for once Open has said that the file does not exist.
  virtual std::unique_ptr<StorageFile> Create(const std::string &name, u64 size, std::string &reason) = 0;
};

} // namespace par2

#endif // PAR2_STORAGE_H
