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
#include "reference_hasher.h"
#include "reference_md5stream.h"
#include "reference_processor.h"

namespace par2
{

#ifdef _MSC_VER
#ifdef _DEBUG
#undef THIS_FILE
static char THIS_FILE[]=__FILE__;
#define new DEBUG_NEW
#endif
#endif

class ReferenceMultiplier
{
public:
  ReedSolomon<Galois16> rs;
};

std::unique_ptr<Processor> NewProcessor(const decltype(Backends::processor)  &factory,
                                        const ProcessorConfig                &config,
                                        std::shared_ptr<ReferenceMultiplier> &multiplier)
{
  if (factory)
    return factory(config);

  if (!multiplier)
    multiplier = std::make_shared<ReferenceMultiplier>();

  return std::unique_ptr<Processor>(new ReferenceProcessor(multiplier->rs, config.numthreads));
}

std::unique_ptr<Hasher> NewHasher(const Backends &backends)
{
  if (backends.hasher)
    return backends.hasher(HasherConfig());

  return std::unique_ptr<Hasher>(new ReferenceHasher());
}

std::unique_ptr<MD5Stream> NewMD5Stream(const Backends &backends)
{
  std::unique_ptr<MD5Stream> stream = backends.md5stream ? backends.md5stream() : nullptr;
  if (!stream)
    stream.reset(new ReferenceMD5Stream());

  return stream;
}

} // namespace par2
