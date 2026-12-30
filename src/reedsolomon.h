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

#ifndef __REEDSOLOMON_H__
#define __REEDSOLOMON_H__

namespace par2
{

// The ReedSolomon object is used to calculate and store the matrix
// used during recovery block creation or data block reconstruction.
//
// During initialisation, one RSOutputRow object is created for each
// recovery block that either needs to be created or is available for
// use.

class RSOutputRow
{
public:
  RSOutputRow(void) {};
  RSOutputRow(bool _present, u16 _exponent) : present(_present), exponent(_exponent) {}

public:
  bool present;
  u16 exponent;
};

template<class g>
class ReedSolomon
{
public:
  typedef g G;

  ReedSolomon(void);
  ~ReedSolomon(void);

  // Set which input blocks are present or missing
  // Some input blocks are present
  bool SetInput(const std::vector<bool> &present);
  // All input blocks are present
  bool SetInput(u32 count);

  // Set which output block are available or need to be computed
  bool SetOutput(bool present, u16 exponent);
  bool SetOutput(bool present, u16 lowexponent, u16 highexponent);

  // Compute the RS Matrix. When more output blocks are present than input
  // blocks are missing, those beyond the number needed stand in for any of
  // the first which cannot rebuild the missing input blocks.
  bool Compute(Par2Observer *observer, const Verbosity verbosity = vbNone);

  // The exponents of the present output blocks the computed matrix uses, in
  // the order their columns follow those of the present input blocks
  std::vector<u16> UsedExponents(void) const;

  // Process a block of data
  bool Process(size_t size,             // The size of the block of data
               u32 inputindex,          // The column in the RS matrix
               const void *inputbuffer, // Buffer containing input data
               u32 outputindex,         // The row in the RS matrix
               void *outputbuffer);     // Buffer containing output data

  // The matrix coefficient for one input block against one output block
  typename g::ValueType GetFactor(u32 inputindex, u32 outputindex) const;

  // Build the table MultiplyAdd uses, unless it has been already. Call this
  // before using MultiplyAdd from several threads.
  void BuildMultiplyTable(void);

  // Multiply a block of data by one coefficient and add it to the output
  bool MultiplyAdd(typename g::ValueType factor,
                   size_t size,
                   const void *inputbuffer,
                   void *outputbuffer);
private:
		bool InternalProcess(const g &factor, size_t size, const void *inputbuffer, void *outputbuffer);	// Optimization

protected:
  // Perform Gaussian Elimination
  bool GaussElim(Par2Observer *observer,
		 const Verbosity verbosity,
		 unsigned int rows,
                 unsigned int leftcols,
                 G *leftmatrix,
                 G *rightmatrix,
                 unsigned int datamissing,
                 unsigned int &failedrow);

  // The two matrices side by side, a line for each row
  std::string Matrices(unsigned int rows,
                       unsigned int leftcols,
                       const G *leftmatrix,
                       const G *rightmatrix) const;

protected:
  u32 inputcount;        // Total number of input blocks

  u32 datapresent;       // Number of input blocks that are present
  u32 datamissing;       // Number of input blocks that are missing
  u32 *datapresentindex; // The index numbers of the data blocks that are present
  u32 *datamissingindex; // The index numbers of the data blocks that are missing

  typename G::ValueType *database;// The "base" value to use for each input block

  u32 outputcount;       // Total number of output blocks

  u32 parpresent;        // Number of output blocks that are present
  u32 parmissing;        // Number of output blocks that are missing
  u32 *parpresentindex;  // The index numbers of the output blocks that are present
  u32 *parmissingindex;  // The index numbers of the output blocks that are missing

  std::vector<RSOutputRow> outputrows; // Details of the output blocks
  std::vector<u32> usedrows;           // The present outputrows used for missing input blocks

  G *leftmatrix;    // The main matrix

  // When the matrices are initialised: values of the form base ^ exponent are
  // stored (where the base values are obtained from database[] and the exponent
  // values are obtained from outputrows[]).

#ifdef LONGMULTIPLY
  GaloisLongMultiplyTable<g> *glmt;  // A multiplication table used by Process(), or null until it is needed
#endif

private:
  // private copy constructor to prevent any misuse.
  ReedSolomon(const ReedSolomon &);
  ReedSolomon& operator=(const ReedSolomon &);
};

template<class g>
inline ReedSolomon<g>::ReedSolomon(void)
: outputrows()
{
  inputcount = 0;

  datapresent = 0;
  datamissing = 0;
  datapresentindex = 0;
  datamissingindex = 0;
  database = 0;

  outputcount = 0;

  parpresent = 0;
  parmissing = 0;
  parpresentindex = 0;
  parmissingindex = 0;

  leftmatrix = 0;

#ifdef LONGMULTIPLY
  glmt = 0;
#endif
}

template<class g>
inline ReedSolomon<g>::~ReedSolomon(void)
{
  delete [] datapresentindex;
  delete [] datamissingindex;
  delete [] database;
  delete [] parpresentindex;
  delete [] parmissingindex;
  delete [] leftmatrix;

#ifdef LONGMULTIPLY
  delete glmt;
#endif
}

template<class g>
inline bool ReedSolomon<g>::Process(size_t size, u32 inputindex, const void *inputbuffer, u32 outputindex, void *outputbuffer)
{
	return MultiplyAdd(GetFactor(inputindex, outputindex), size, inputbuffer, outputbuffer);
}

template<class g>
inline void ReedSolomon<g>::BuildMultiplyTable(void)
{
#ifdef LONGMULTIPLY
  if (glmt == 0)
    glmt = new GaloisLongMultiplyTable<g>;
#endif
}

template<class g>
inline bool ReedSolomon<g>::MultiplyAdd(typename g::ValueType factor, size_t size, const void *inputbuffer, void *outputbuffer)
{
  // Optimization: it occurs frequently the function exits early on, so inline the start.
  // This resulted in a speed gain of approx. 8% in repairing.

  // Do nothing if the factor happens to be 0
  if (factor == 0)
    return eSuccess;
  BuildMultiplyTable();
  return this->InternalProcess (g(factor), size, inputbuffer, outputbuffer);
}

template<class g>
inline std::vector<u16> ReedSolomon<g>::UsedExponents(void) const
{
  std::vector<u16> exponents;
  for (u32 row : usedrows)
  {
    exponents.push_back(outputrows[row].exponent);
  }
  return exponents;
}

template<class g>
inline typename g::ValueType ReedSolomon<g>::GetFactor(u32 inputindex, u32 outputindex) const
{
	return leftmatrix[outputindex * (datapresent + datamissing) + inputindex].Value();
}

u32 gcd(u32 a, u32 b);

// Record whether the recovery block with the specified
// exponent values is present or missing.
template<class g>
inline bool ReedSolomon<g>::SetOutput(bool present, u16 exponent)
{
  // Store the exponent and whether or not the recovery block is present or missing
  outputrows.push_back(RSOutputRow(present, exponent));

  outputcount++;

  // Update the counts.
  if (present)
  {
    parpresent++;
  }
  else
  {
    parmissing++;
  }

  return true;
}

// Record whether the recovery blocks with the specified
// range of exponent values are present or missing.
template<class g>
inline bool ReedSolomon<g>::SetOutput(bool present, u16 lowexponent, u16 highexponent)
{
  for (unsigned int exponent=lowexponent; exponent<=highexponent; exponent++)
  {
    if (!SetOutput(present, exponent))
      return false;
  }

  return true;
}

// Construct the Vandermonde matrix and solve it if necessary
template<class g>
inline bool ReedSolomon<g>::Compute(Par2Observer *observer, const Verbosity verbosity)
{
  u32 outcount = datamissing + parmissing;
  u32 incount = datapresent + datamissing;

  if (datamissing > parpresent)
  {
    return false;
  }
  else if (outcount == 0)
  {
    return false;
  }

  ProgressMeter<u32> progress(datamissing+parmissing, phConstructing, observer);

  /*  Layout of RS Matrix:
      NOTE: The second set of columns represents the parity vectors present,
      but this only uses datamissing of them.  Otherwise, it is over constrained.

                                       datamissing
                     datapresent      <=parpresent        datamissing       parmissing
               /                     |             \ /                     |           \
               |           (ppi[row])|             | |           (ppi[row])|           |
   datamissing |          ^          |      I      | |          ^          |     0     |
               |(dpi[col])           |             | |(dmi[col])           |           |
               +---------------------+-------------+ +---------------------+-----------+
               |           (pmi[row])|             | |           (pmi[row])|           |
   parmissing  |          ^          |      0      | |          ^          |     I     |
               |(dpi[col])           |             | |(dmi[col])           |           |
               \                     |             / \                     |           /
  */

  // The present recovery blocks, of which the first datamissing are used
  std::vector<u32> candidates;
  for (u32 index=0; index<outputrows.size(); index++)
  {
    if (outputrows[index].present)
    {
      candidates.push_back(index);
    }
  }
  usedrows.assign(candidates.begin(), candidates.begin() + datamissing);
  size_t nextcandidate = datamissing;

  for (;;)
  {
    // Allocate the left hand matrix

    delete [] leftmatrix;
    leftmatrix = new G[outcount * incount];
    std::fill(leftmatrix, leftmatrix + outcount * incount, G(0));

    // Allocate the right hand matrix only if we are recovering

    G *rightmatrix = 0;
    if (datamissing > 0)
    {
      rightmatrix = new G[outcount * outcount];
      std::fill(rightmatrix, rightmatrix + outcount * outcount, G(0));
    }

    // Fill in the two matrices:

    // One row for each present recovery block that will be used for a missing data block
    for (unsigned int row=0; row<datamissing; row++)
    {
      progress.Update(row);

      u16 exponent = outputrows[usedrows[row]].exponent;

      // One column for each present data block
      for (unsigned int col=0; col<datapresent; col++)
      {
        leftmatrix[row * incount + col] = G(database[datapresentindex[col]]).pow(exponent);
      }
      // One column for each each present recovery block that will be used for a missing data block
      for (unsigned int col=0; col<datamissing; col++)
      {
        leftmatrix[row * incount + col + datapresent] = (row == col) ? 1 : 0;
      }

      if (datamissing > 0)
      {
        // One column for each missing data block
        for (unsigned int col=0; col<datamissing; col++)
        {
          rightmatrix[row * outcount + col] = G(database[datamissingindex[col]]).pow(exponent);
        }
        // One column for each missing recovery block
        for (unsigned int col=0; col<parmissing; col++)
        {
          rightmatrix[row * outcount + col + datamissing] = 0;
        }
      }
    }
    // One row for each recovery block being computed
    std::vector<RSOutputRow>::const_iterator outputrow = outputrows.begin();
    for (unsigned int row=0; row<parmissing; row++)
    {
      progress.Update(row+datamissing);

      // Get the exponent of the next missing recovery block
      while (outputrow->present)
      {
        outputrow++;
      }
      u16 exponent = outputrow->exponent;

      // One column for each present data block
      for (unsigned int col=0; col<datapresent; col++)
      {
        leftmatrix[(row+datamissing) * incount + col] = G(database[datapresentindex[col]]).pow(exponent);
      }
      // One column for each each present recovery block that will be used for a missing data block
      for (unsigned int col=0; col<datamissing; col++)
      {
        leftmatrix[(row+datamissing) * incount + col + datapresent] = 0;
      }

      if (datamissing > 0)
      {
        // One column for each missing data block
        for (unsigned int col=0; col<datamissing; col++)
        {
          rightmatrix[(row+datamissing) * outcount + col] = G(database[datamissingindex[col]]).pow(exponent);
        }
        // One column for each missing recovery block
        for (unsigned int col=0; col<parmissing; col++)
        {
          rightmatrix[(row+datamissing) * outcount + col + datamissing] = (row == col) ? 1 : 0;
        }
      }

      outputrow++;
    }
    progress.Update(datamissing+parmissing);

    // Solve the matrices only if recovering data
    if (datamissing == 0)
    {
      return true;
    }

    // Perform Gaussian Elimination and then delete the right matrix (which
    // will no longer be required).
    unsigned int failedrow = 0;
    bool success = GaussElim(observer, verbosity, outcount, incount, leftmatrix, rightmatrix, datamissing, failedrow);
    delete [] rightmatrix;
    if (success)
    {
      return true;
    }

    if (nextcandidate == candidates.size())
    {
      return false;
    }

    // Replace the recovery block left without a pivot with the next one
    usedrows.erase(usedrows.begin() + failedrow);
    usedrows.push_back(candidates[nextcandidate++]);
  }
}

// The two matrices side by side, a line for each row
template<class g>
inline std::string ReedSolomon<g>::Matrices(unsigned int rows, unsigned int leftcols, const G *leftmatrix, const G *rightmatrix) const
{
  std::ostringstream text;

  for (unsigned int row=0; row<rows; row++)
  {
    if (row > 0)
      text << '\n';

    text << ((row==0) ? "/"    : (row==rows-1) ? "\\"    : "|");
    for (unsigned int col=0; col<leftcols; col++)
    {
      text << " "
           << std::hex << std::setw(G::Bits>8?4:2) << std::setfill('0')
           << (unsigned int)leftmatrix[row*leftcols+col];
    }
    text << ((row==0) ? " \\ /" : (row==rows-1) ? " / \\" : " | |");
    for (unsigned int col=0; col<rows; col++)
    {
      text << " "
           << std::hex << std::setw(G::Bits>8?4:2) << std::setfill('0')
           << (unsigned int)rightmatrix[row*rows+col];
    }
    text << ((row==0) ? " \\"   : (row==rows-1) ? " /"    : " | |");

    text << std::dec << std::setw(0) << std::setfill(' ');
  }

  return text.str();
}

// Use Gaussian Elimination to solve the matrices
template<class g>
inline bool ReedSolomon<g>::GaussElim(Par2Observer *observer, const Verbosity verbosity, unsigned int rows, unsigned int leftcols, G *leftmatrix, G *rightmatrix, unsigned int datamissing, unsigned int &failedrow)
{
  if (observer && verbosity >= vbDebug)
    observer->OnDetail(vbDebug, Matrices(rows, leftcols, leftmatrix, rightmatrix));

  // Solve one row at a time

  ProgressMeter<u32> progress(datamissing*rows, phSolving, observer);

  // Which of the rows as given each row now is
  std::vector<unsigned int> order(datamissing);
  for (unsigned int row=0; row<datamissing; row++)
  {
    order[row] = row;
  }

  // For each row in the matrix
  for (unsigned int row=0; row<datamissing; row++)
  {
    // Swap in a later row with a non zero pivot value if this one has none
    if (rightmatrix[row * rows + row] == 0)
    {
      unsigned int pivotrow = row + 1;
      while (pivotrow < datamissing && rightmatrix[pivotrow * rows + row] == 0)
      {
        pivotrow++;
      }
      if (pivotrow == datamissing)
      {
        failedrow = order[row];
        return false;
      }

      std::swap(order[row], order[pivotrow]);
      std::swap_ranges(leftmatrix + row * leftcols, leftmatrix + (row + 1) * leftcols, leftmatrix + pivotrow * leftcols);
      std::swap_ranges(rightmatrix + row * rows, rightmatrix + (row + 1) * rows, rightmatrix + pivotrow * rows);
    }

    // Get the pivot value.
    G pivotvalue = rightmatrix[row * rows + row];

    // If the pivot value is not 1, then the whole row has to be scaled
    if (pivotvalue != 1)
    {
      for (unsigned int col=0; col<leftcols; col++)
      {
        if (leftmatrix[row * leftcols + col] != 0)
        {
          leftmatrix[row * leftcols + col] /= pivotvalue;
        }
      }
      rightmatrix[row * rows + row] = 1;
      for (unsigned int col=row+1; col<rows; col++)
      {
        if (rightmatrix[row * rows + col] != 0)
        {
          rightmatrix[row * rows + col] /= pivotvalue;
        }
      }
    }

    // For every other row in the matrix
    for (unsigned int row2=0; row2<rows; row2++)
    {
      progress.Update(row*rows+row2);

      if (row != row2)
      {
        // Get the scaling factor for this row.
        G scalevalue = rightmatrix[row2 * rows + row];

        if (scalevalue == 1)
        {
          // If the scaling factor happens to be 1, just subtract rows
          for (unsigned int col=0; col<leftcols; col++)
          {
            if (leftmatrix[row * leftcols + col] != 0)
            {
              leftmatrix[row2 * leftcols + col] -= leftmatrix[row * leftcols + col];
            }
          }

          for (unsigned int col=row; col<rows; col++)
          {
            if (rightmatrix[row * rows + col] != 0)
            {
              rightmatrix[row2 * rows + col] -= rightmatrix[row * rows + col];
            }
          }
        }
        else if (scalevalue != 0)
        {
          // If the scaling factor is not 0, then compute accordingly.
          for (unsigned int col=0; col<leftcols; col++)
          {
            if (leftmatrix[row * leftcols + col] != 0)
            {
              leftmatrix[row2 * leftcols + col] -= leftmatrix[row * leftcols + col] * scalevalue;
            }
          }

          for (unsigned int col=row; col<rows; col++)
          {
            if (rightmatrix[row * rows + col] != 0)
            {
              rightmatrix[row2 * rows + col] -= rightmatrix[row * rows + col] * scalevalue;
            }
          }
        }
      }
    }
  }
  progress.Update(datamissing*rows);

  if (observer && verbosity >= vbDebug)
    observer->OnDetail(vbDebug, Matrices(rows, leftcols, leftmatrix, rightmatrix));

  return true;
}


} // namespace par2

#endif // __REEDSOLOMON_H__
