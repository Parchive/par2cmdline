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

#ifndef __REFERENCEBACKENDS_H__
#define __REFERENCEBACKENDS_H__

#include <memory>

#include <par2/backends.h>

namespace par2
{

// The multiply table which the reference processors of a rebuild share
class ReferenceMultiplier;

// The processor factory builds, or the reference processor where factory is
// empty, which multiplies with multiplier and makes it when there is none yet.
// Null when factory builds nothing.
std::unique_ptr<Processor> NewProcessor(const decltype(Backends::processor)  &factory,
                                        const ProcessorConfig                &config,
                                        std::shared_ptr<ReferenceMultiplier> &multiplier);

// The hasher the application supplied, or the reference one where it supplied
// no factory. Null when its factory builds nothing.
std::unique_ptr<Hasher> NewHasher(const Backends &backends);

// The MD5 stream the application supplied, or the reference one
std::unique_ptr<MD5Stream> NewMD5Stream(const Backends &backends);

} // namespace par2

#endif // __REFERENCEBACKENDS_H__
