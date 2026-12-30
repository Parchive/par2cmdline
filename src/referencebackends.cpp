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

#ifndef PAR2_NO_REFERENCE_PROCESSOR
#include "reference_processor.h"
#endif
#ifndef PAR2_NO_REFERENCE_HASHER
#include "reference_hasher.h"
#endif
#ifndef PAR2_NO_REFERENCE_MD5
#include "reference_md5stream.h"
#endif

namespace par2
{

#ifdef _MSC_VER
#ifdef _DEBUG
#undef THIS_FILE
static char THIS_FILE[]=__FILE__;
#define new DEBUG_NEW
#endif
#endif

BackendMissing::BackendMissing(const std::string &backend, const std::string &option)
: std::runtime_error("The application supplied no " + backend + " which could be used, and the library was built without its own ("
                     + option + "=OFF)")
{
}

static BackendMissing NoProcessor(void) {return BackendMissing("processor", "PAR2_REFERENCE_PROCESSOR");}
static BackendMissing NoHasher(void) {return BackendMissing("hasher", "PAR2_REFERENCE_HASHER");}
static BackendMissing NoMD5Stream(void) {return BackendMissing("MD5 stream", "PAR2_REFERENCE_MD5");}

#ifndef PAR2_NO_REFERENCE_PROCESSOR

static const bool hasprocessor = true;

class ReferenceMultiplier
{
public:
  ReedSolomon<Galois16> rs;
};

static std::unique_ptr<Processor> BuildProcessor(const ProcessorConfig &config, std::shared_ptr<ReferenceMultiplier> &multiplier)
{
  if (!multiplier)
    multiplier = std::make_shared<ReferenceMultiplier>();

  return std::unique_ptr<Processor>(new ReferenceProcessor(multiplier->rs, config.numthreads));
}

#else

static const bool hasprocessor = false;

static std::unique_ptr<Processor> BuildProcessor(const ProcessorConfig &, std::shared_ptr<ReferenceMultiplier> &)
{
  throw NoProcessor();
}

#endif

#ifndef PAR2_NO_REFERENCE_HASHER

static const bool hashasher = true;

static std::unique_ptr<Hasher> BuildHasher(void)
{
  return std::unique_ptr<Hasher>(new ReferenceHasher());
}

#else

static const bool hashasher = false;

static std::unique_ptr<Hasher> BuildHasher(void)
{
  throw NoHasher();
}

#endif

#ifndef PAR2_NO_REFERENCE_MD5

static const bool hasmd5stream = true;

static std::unique_ptr<MD5Stream> BuildMD5Stream(void)
{
  return std::unique_ptr<MD5Stream>(new ReferenceMD5Stream());
}

#else

static const bool hasmd5stream = false;

static std::unique_ptr<MD5Stream> BuildMD5Stream(void)
{
  throw NoMD5Stream();
}

#endif

void RequireBackends(const Backends &backends, bool wantsprocessor)
{
  if (wantsprocessor && !hasprocessor && !backends.processor)
    throw NoProcessor();
  if (!hashasher && !(backends.hasher && backends.hasher(HasherConfig())))
    throw NoHasher();
  if (!hasmd5stream && !(backends.md5stream && backends.md5stream()))
    throw NoMD5Stream();
}

std::unique_ptr<Processor> NewProcessor(const decltype(Backends::processor)  &factory,
                                        const ProcessorConfig                &config,
                                        std::shared_ptr<ReferenceMultiplier> &multiplier)
{
  return factory ? factory(config) : BuildProcessor(config, multiplier);
}

std::unique_ptr<Hasher> NewHasher(const Backends &backends)
{
  return backends.hasher ? backends.hasher(HasherConfig()) : BuildHasher();
}

std::unique_ptr<MD5Stream> NewMD5Stream(const Backends &backends)
{
  std::unique_ptr<MD5Stream> stream = backends.md5stream ? backends.md5stream() : nullptr;
  if (!stream)
    stream = BuildMD5Stream();

  return stream;
}

} // namespace par2
