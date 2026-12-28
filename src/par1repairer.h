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

#ifndef __PAR1REPAIRER_H__
#define __PAR1REPAIRER_H__

namespace par2
{

class Par1Repairer
{
public:
  Par1Repairer(std::ostream &sout, std::ostream &serr, const NoiseLevel noiselevel, Par2Observer *observer, const Backends &backends);
  ~Par1Repairer(void);

  Result Process(const size_t memorylimit,
		 // basepath is not used by Par1
		 const u32 nthreads,
		 // filethreads is not used by Par1
		 std::string parfilename,
		 const std::vector<std::string> &extrafiles,
		 const bool dorepair,   // derived from operation
		 const bool purgefiles
		 // skipdata is not used by Par1
		 // skipleaway is not used by Par1
		 );

protected:
  // Load the main PAR file
  bool LoadRecoveryFile(std::string filename);

  // Test whether a filename has a .PAR / .par / .pNN extension
  static bool IsParFilename(const std::string &filename);

  // Load other PAR files related to the main PAR file
  bool LoadOtherRecoveryFiles(std::string filename);

  // Load any extra PAR files specified on the command line
  bool LoadExtraRecoveryFiles(const std::vector<std::string> &extrafiles);

  // Check for the existence of and verify each of the source files
  bool VerifySourceFiles(void);

  // Check any other files specified on the command line to see if they are
  // actually copies of the source files that have the wrong filename
  bool VerifyExtraFiles(const std::vector<std::string> &extrafiles);

  // Attempt to match the data in the DiskFile with the source file
  bool VerifyDataFile(DiskFile *diskfile, Par1RepairerSourceFile *sourcefile);

  // Determine how many files are missing, damaged etc.
  void UpdateVerificationResults(void);

  // Check the verification results and report the details
  bool CheckVerificationResults(void);

  // Rename any damaged or missnamed target files.
  bool RenameTargetFiles(void);

  // Work out which files are being repaired, create them, and allocate
  // target DataBlocks to them, and remember them for later verification.
  bool CreateTargetFiles(void);

  // Work out which data blocks are available, which need to be recreated,
  // and compute the appropriate Reed Solomon matrix.
  Result ComputeRSmatrix(void);

  // Allocate memory buffers for reading and writing data to disk.
  bool AllocateBuffers(size_t memorylimit);

  // Read source data, process it through the RS matrix and write it to disk.
  bool ProcessData(u64 blockoffset, size_t blocklength, ProgressMeter<u64> &progress);

  // Verify that all of the reconstructed target files are now correct
  bool VerifyTargetFiles(void);

  // Delete incomplete replacements and restore the damaged files
  bool DeleteIncompleteTargetFiles(void);

  // list the files needing verification
  bool RemoveBackupFiles(void);
  bool RemoveParFiles(void);

protected:
  std::ostream &sout; // stream for output (for commandline, this is cout)
  std::ostream &serr; // stream for errors (for commandline, this is cerr)
  const NoiseLevel   noiselevel;              // How noisy we should be
  Par2Observer      *observer;                // Told of progress and of what goes wrong
  const Backends     backends;                // The implementations the application supplied
  ErrorLog           errorlog;                // Offers what goes wrong to the observer

  std::string               searchpath;              // Where to find files on disk
  DiskFileMap               diskfilemap;             // Map from filename to DiskFile

  std::map<u32, DataBlock*> recoveryblocks;          // The recovery data (mapped by exponent)

  unsigned char            *filelist;
  u32                       filelistsize;

  u64                       blocksize;               // The size of recovery and data blocks
  u64                       chunksize;               // How much of a block can be processed.

  std::vector<Par1RepairerSourceFile*> sourcefiles;
  std::vector<Par1RepairerSourceFile*> extrafiles;

  u32                       completefilecount;
  u32                       renamedfilecount;
  u32                       damagedfilecount;
  u32                       missingfilecount;

  std::list<Par1RepairerSourceFile*> verifylist;
  std::vector<DiskFile*>                   backuplist;   // Those source files backups
  std::map<const DiskFile*, std::string>   backupnames;  // What each backup was called before it was renamed
  std::list<std::string>             parlist;      // list of par files

  std::vector<DataBlock*>   inputblocks;             // Which DataBlocks will be read from disk
  std::vector<DataBlock*>   outputblocks;            // Which DataBlocks have to calculated using RS

  ReedSolomon<Galois8>      rs;                      // The Reed Solomon matrix.

  size_t                    inputbuffersize;
  u8                       *inputbuffer;             // Buffer for reading DataBlocks (chunksize)
  size_t                    outputbufferalignment;
  size_t                    outputbuffersize;
  u8                       *outputbuffer;            // Buffer for writing DataBlocks (chunksize * missingblockcount)
  bool                      ignore16kfilehash;       // The 16k file hash values may be invalid
};

// The tool's verify and repair of a PAR1 set, in one call
Result par1repair(std::ostream &sout,
                  std::ostream &serr,
                  const NoiseLevel noiselevel,
                  const size_t memorylimit,
                  const u32 nthreads,
                  const std::string &parfilename,
                  const std::vector<std::string> &extrafiles,
                  const bool dorepair,
                  const bool purgefiles,
                  Par2Observer *observer,
                  const Backends &backends);

} // namespace par2

#endif // __PAR1REPAIRER_H__
