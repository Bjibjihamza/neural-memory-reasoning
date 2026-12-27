# Material of others

Our reading of the license texts, checked on 2026-12-27. Not legal advice.

| Material | Where | License | What we do |
|---|---|---|---|
| **bAbI tasks data**, version 1.2, Copyright (c) 2015-present, Facebook, Inc. | changed stories in `data/distractors/` (`stories.zip`); example sentences in the notebooks, the tests and the paper | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), `LICENSE.txt` in the official archive | Attribution, and a note on the changes in `data/distractors/SOURCE.txt`. The original archive is not copied |
| **MemN2N code**, [facebook/MemNN](https://github.com/facebook/MemNN), file `MemN2N-babi-matlab/train.m` | function `literal_noise` in `experiments/lab12_followup/followup.py`, a translation of a few lines, used only in a test | BSD, text below | Notice kept next to the function and here |
| **plainnat.bst**, Copyright 1993-2007 Patrick W Daly | `reports/paper/style/paper.bst`, a changed copy under a new name | [LaTeX Project Public License](https://www.latex-project.org/lppl/) | Notice and list of changes kept in the file. A license for our code does not apply to this file |

Our model code was written from the description in the MemN2N paper (Sukhbaatar et al., 2015). Python packages are installed by the reader and are not copied. `code.zip` leaves out one picture of the project proposal (`reports/proposal/*.png`), an AI-assisted illustration that is not a diagram of our model and is not used in the paper.

## License text of facebook/MemNN

```
BSD License

For Memory Networks software

Copyright (c) 2015-present, Facebook, Inc. All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

 * Neither the name Facebook nor the names of its contributors may be used to
   endorse or promote products derived from this software without specific
   prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
