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


#include "libpar2internal.h"
#include "storedfile.h"

namespace par2
{

DiskFile *OpenStoredFile(Storage &storage, ErrorLog &errorlog,
                         const std::string &name, const std::string &pathname)
{
  std::string reason;
  std::unique_ptr<StorageFile> file = storage.Open(name, reason);
  if (!file)
  {
    if (!reason.empty())
      errorlog.Record(ecFileOpenFailed, "Could not open " + name + ": " + reason, pathname);

    return 0;
  }

  return new DiskFile(&errorlog, pathname, name, std::move(file));
}

DiskFile *CreateStoredFile(Storage &storage, ErrorLog &errorlog,
                           const std::string &name, const std::string &pathname, const u64 filesize)
{
  std::string reason;

  // A file which already exists but was never scanned is not written over
  if (storage.Open(name, reason))
  {
    errorlog.Record(ecNotVerified, "The file already exists but was not scanned", pathname);
    return 0;
  }

  if (!reason.empty())
  {
    errorlog.Record(ecFileOpenFailed, "Could not open " + name + ": " + reason, pathname);
    return 0;
  }

  std::unique_ptr<StorageFile> file = storage.Create(name, filesize, reason);
  if (!file)
  {
    errorlog.Record(ecFileCreateFailed, "Could not create " + name + ": " + reason, pathname);
    return 0;
  }

  return new DiskFile(&errorlog, pathname, name, std::move(file));
}

} // namespace par2
