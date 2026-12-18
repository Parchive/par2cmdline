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

#ifndef __DISKFILE_H__
#define __DISKFILE_H__


// MAX_LENGTH is the maximum read/write size.  It can be OS-dependant.
// The "& ~7" is to make it 8-byte aligned.
// LengthType is the type required for the read/write by the OS.
#ifdef _WIN32
#define MAX_LENGTH (0xffffffffUL & ~7)
#define LengthType DWORD
#else // !_WIN32
#define MAX_LENGTH (0xffffffffUL & ~7)
#define LengthType size_t
#endif


#include <list>
#include <map>
#include <sstream>
#include <vector>
#include <memory>
#include <utility>

#include "errorlog.h"

namespace par2
{

// A disk file can be any type of file that par2cmdline needs
// to read or write data from or to.

class DiskFile
{
public:
  // errorlog records what goes wrong for the application to read back. Files
  // whose failures the caller means to tolerate are given none.
  explicit DiskFile(ErrorLog *errorlog = 0);

  // A data file a storage holds, at the path it would have on disk, with the
  // name the set records for it. Reads and writes go to the storage, Open and
  // Close do no I/O, and it cannot be renamed or deleted.
  DiskFile(ErrorLog *errorlog, std::string filename, std::string storedname,
           std::unique_ptr<StorageFile> storagefile);
  ~DiskFile(void);

  // Whether a storage holds the file
  bool IsStored(void) const {return storagefile != 0;}

  // Ensures the specified path's parent directory exists
  bool CreateParentDirectory(std::string pathname);

  // Create a file and set its length
  bool Create(std::string filename, u64 filesize);

  // Open an existing file for reading and writing, without creating or
  // truncating it. Refuses anything but a regular file with one link which is
  // unchanged since Open last opened it, saying why in reason.
  bool OpenForUpdate(std::string *reason = 0);

  // Write some data to the file
  // maxlength should be the default value, except during testing.
  bool Write(u64 offset, const void *buffer, size_t length,
	     LengthType maxlength = MAX_LENGTH);

  // Open the file
  bool Open(void);
  bool Open(const std::string &filename);
  bool Open(const std::string &filename, u64 filesize);

  // Check to see if the file is open
#ifdef _WIN32
  bool IsOpen(void) const {return storagefile ? storedopen : hFile != INVALID_HANDLE_VALUE;}
#else
  bool IsOpen(void) const {return storagefile ? storedopen : fd >= 0;}
#endif

  // Read some data from the file
  // maxlength should be the default value, except during testing.
  bool Read(u64 offset, void *buffer, size_t length,
	    LengthType maxlength = MAX_LENGTH);

  // Close the file, false when the system reports that closing it failed
  bool Close(void);

  // Get the size of the file
  u64 FileSize(void) const {return filesize;}

  // Get the name of the file
  std::string FileName(void) const {return filename;}

  // Does the file exist
  bool Exists(void) const {return exists;}

  // Rename the file
  bool Rename(void); // Pick a filename automatically
  bool Rename(std::string filename);

  // Rename the file, giving the reason it could not be rather than recording
  // it. A directory it could not create is still recorded.
  bool Rename(std::string filename, std::string &reason);

  // Delete the file
  bool Delete(void);

public:
  static std::string GetCanonicalPathname(std::string filename);

  static void SplitFilename(std::string filename, std::string &path, std::string &name);
  static void SplitRelativeFilename(std::string filename, std::string basepath, std::string &name);
  static std::string SplitRelativeFilename(const std::string& filename, const std::string& basepath)
  {
    std::string ret;
    SplitRelativeFilename(filename, basepath, ret);
    return ret;
  }

  static bool FileExists(std::string filename);

  // Check whether a directory between basepath and filename is a link, which
  // would place filename somewhere other than under basepath.
  static bool HasLinkedDirectory(const std::string &basepath, const std::string &filename);
  static bool DirectoryExists(std::string path);
  static u64 GetFileSize(std::string filename);

  // Search the specified path for files which match the specified wildcard
  // and return their names in a list.
  static std::unique_ptr< std::list<std::string> > FindFiles(std::string path, std::string wildcard, bool recursive, bool followlinks = false);

  // The directories in the specified path, not following symlinks.
  static std::unique_ptr< std::list<std::string> > FindDirectories(std::string path);

protected:
  // One failure, recorded for the application as one line of text.
  class Failure
  {
  public:
    Failure(const DiskFile &file, const ErrorCode code, std::string name)
      : file(file), code(code), name(std::move(name)), message() {}

    ~Failure(void);

    template<typename T>
    Failure &operator<<(const T &value) {message << value; return *this;}

  private:
    const DiskFile &file;
    const ErrorCode code;
    const std::string name;
    std::ostringstream message;
  };

  // NOTE: These are pointers so that the operator= works correctly.
  // The references used elsewhere cannot be reassigned.
  // (Operator= is needed when vectors are resized.)
  ErrorLog *errorlog; // where failures are recorded, or 0 for none

  std::string filename;
  u64    filesize;
  u64    modified;  // When the file was last written, as Open found it

  // OS file handle
#ifdef _WIN32
  HANDLE hFile;
#else
  int    fd;
#endif

  // Does the file exist
  bool   exists;

  // Rename the file into a directory which already exists
  bool MoveTo(std::string filename, std::string &reason);

  // The storage holding the file, or null for one on disk
  std::shared_ptr<StorageFile> storagefile;
  std::string storedname;  // The name the set records for it
  bool storedopen = false;

  bool OpenStored(void);
  bool ReadStored(u64 offset, void *buffer, size_t length);
  bool WriteStored(u64 offset, const void *buffer, size_t length);

  // Record that something the file cannot do was asked of it
  bool RefuseStored(const char *what);

protected:
#ifdef _WIN32
  static std::string ErrorMessage(DWORD error);
#endif
};

// This class keeps track of which DiskFile objects exist
// and which file on disk they are associated with.
// It is used to avoid a file being processed twice.
class DiskFileMap
{
public:
  DiskFileMap(void);
  ~DiskFileMap(void);

  bool Insert(DiskFile *diskfile);
  void Remove(DiskFile *diskfile);
  DiskFile* Find(std::string filename) const;

  // Every file in the map
  std::vector<DiskFile*> Files(void) const;

protected:
  std::map<std::string, DiskFile*>    diskfilemap;             // Map from filename to DiskFile
};

class FileSizeCache
{
public:
  FileSizeCache();
  u64 get(const std::string &filename);
protected:
  std::map<std::string, u64> cache;
};

} // namespace par2

#endif // __DISKFILE_H__
