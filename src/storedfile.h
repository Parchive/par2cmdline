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


#ifndef __STOREDFILE_H__
#define __STOREDFILE_H__

#include <string>

#include <par2/storage.h>

namespace par2
{

class DiskFile;
class ErrorLog;

// Open the file of that name in storage. Null when it does not exist, and when
// it could not be opened, which is recorded. Failures are recorded under
// pathname, where the file would be on disk.
DiskFile *OpenStoredFile(Storage &storage, ErrorLog &errorlog,
                         const std::string &name, const std::string &pathname);

// Create the file of that name in storage. Null, which is recorded, when it
// already exists or could not be created.
DiskFile *CreateStoredFile(Storage &storage, ErrorLog &errorlog,
                           const std::string &name, const std::string &pathname, u64 filesize);

} // namespace par2

#endif // __STOREDFILE_H__
