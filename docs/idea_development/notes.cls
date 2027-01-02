%% =====================================================================
%%  notes.cls -- class for personal notes and write-ups
%% =====================================================================
%%
%%  Lineage: grew out of the harvardml assignment class (Ryan Adams,
%%  Harvard SEAS, 2013, itself based on the HMC Math Dept. template by
%%  Eric J. Malm) plus the long preamble that used to live in main.tex.
%%  Rewritten as a self-contained class, 2026-09-17.
%%
%%  Usage
%%  -----
%%    \documentclass{notes}                % 11pt, letterpaper (defaults)
%%    \documentclass[12pt,a4paper]{notes}  % any article option passes through
%%
%%    \title{...}    -> left running header  (and PDF title)
%%    \author{...}   -> right running header (and PDF author)
%%    \date{...}     -> right footer "last revised: ..." (default \today;
%%                      \date{} removes it)
%%
%%  Any header/footer field can be overridden with fancyhdr commands in
%%  the preamble, e.g.  \fancyhead[R]{...}  or  \fancyfoot[R]{}.
%%
%%  Environments   problem   framed, numbered block, kept on one page
%%                 boxsec    framed block of text, may break across pages
%%  Table columns  L{w} C{w} R{w}   fixed-width, vertically centred
%%  Macros         \hi \hcyan \circled \todo \done \itemTri \HRule \rr \nl
%%
%%  Contents
%%     1. Options and base class        9. Sectioning, ToC, spacing
%%     2. Fonts                        10. Code and algorithms
%%     3. Page geometry                11. Boxes and theorem-like envs
%%     4. Mathematics                  12. Document metadata
%%     5. Colours                      13. Bibliography, notes, hyperlinks
%%     6. Graphics and floats          14. Headers and footers
%%     7. Tables                       15. Shorthand macros
%%     8. Lists
%% =====================================================================

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{notes}[2026/09/17 v1.0 Personal notes class]


%% ---------------------------------------------------------------------
%%  1. Options and base class
%% ---------------------------------------------------------------------
%  Font size is resolved here instead of being passed straight through:
%  article processes size options in a fixed order, so handing it both a
%  default and a user choice would always let the larger one win.
\newcommand*{\notes@ptsize}{11pt}
\DeclareOption{10pt}{\renewcommand*{\notes@ptsize}{10pt}}
\DeclareOption{11pt}{\renewcommand*{\notes@ptsize}{11pt}}
\DeclareOption{12pt}{\renewcommand*{\notes@ptsize}{12pt}}
%  Everything else (letterpaper, a4paper, twoside, ...) goes to article.
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax
\LoadClass[\notes@ptsize]{article}        % article defaults to letterpaper


%% ---------------------------------------------------------------------
%%  2. Fonts
%% ---------------------------------------------------------------------
\RequirePackage[T1]{fontenc}
\RequirePackage{mathpazo}                 % Palatino text with matching maths
\renewcommand*{\sfdefault}{phv}           % Helvetica for sans-serif
\renewcommand*{\ttdefault}{pcr}           % Courier for monospace


%% ---------------------------------------------------------------------
%%  3. Page geometry
%% ---------------------------------------------------------------------
%  On letter paper this gives a 6.5in x 8.5in text block.
\RequirePackage{geometry}
\geometry{
  left=1in, right=1in,
  top=1.25in, bottom=1.25in,
  headheight=15pt, headsep=0.2in,
  footskip=30pt
}


%% ---------------------------------------------------------------------
%%  4. Mathematics
%% ---------------------------------------------------------------------
\RequirePackage{amsmath}
\RequirePackage{amssymb}
\RequirePackage{amsthm}
\RequirePackage{bm}                       % \bm{}: bold maths symbols
\RequirePackage{cancel}                   % \cancel{}: diagonal strike-out


%% ---------------------------------------------------------------------
%%  5. Colours
%% ---------------------------------------------------------------------
\RequirePackage[table]{xcolor}            % [table] adds \cellcolor, \rowcolor
%  Grey ramp, light to dark.
\definecolor{grey1}{RGB}{192,192,192}
\definecolor{grey2}{RGB}{178,178,178}
\definecolor{grey3}{RGB}{150,150,150}
\definecolor{grey4}{RGB}{119,119,119}
\definecolor{grey5}{RGB}{77,77,77}
%  Softer accent colours. These deliberately replace xcolor's built-in
%  red/green/blue/yellow everywhere (text, boxes, \hi highlights).
\definecolor{green}{RGB}{112,173,71}
\definecolor{blue}{RGB}{68,115,196}
\definecolor{red}{RGB}{192,0,0}
\definecolor{yellow}{RGB}{255,192,0}


%% ---------------------------------------------------------------------
%%  6. Graphics and floats
%% ---------------------------------------------------------------------
\RequirePackage{graphicx}
\RequirePackage{epstopdf}                 % convert .eps (and .tif, below) on the fly
\epstopdfsetup{outdir=./}
%  .tif -> .png through ImageMagick; needs  pdflatex -shell-escape.
\epstopdfDeclareGraphicsRule{.tif}{png}{.png}{convert #1 \OutputFile}
\RequirePackage{pdfpages}                 % \includepdf
\RequirePackage{pdflscape}                % landscape environment, rotated in the viewer
\RequirePackage{rotating}                 % sidewaysfigure, sidewaystable
\RequirePackage{caption}
\RequirePackage{subcaption}
\captionsetup{font=footnotesize, aboveskip=0pt, belowskip=-10pt}
% Table captions sit above the table, so the gap under the caption is aboveskip.
\captionsetup[table]{position=top, aboveskip=10pt, belowskip=6pt}
\setlength{\intextsep}{10pt plus 2pt minus 2pt}   % space around in-text floats


%% ---------------------------------------------------------------------
%%  7. Tables
%% ---------------------------------------------------------------------
\RequirePackage{array}
\RequirePackage{multirow}
%  Extra space between table text and the surrounding \hline rules.
\setlength{\extrarowheight}{3pt}
\renewcommand{\arraystretch}{1.2}
%  Fixed-width, vertically centred columns that allow \newline in a cell:
%    L{3cm}   C{3cm}   R{3cm}
\newcolumntype{L}[1]{>{\raggedright\let\newline\\\arraybackslash\hspace{0pt}}m{#1}}
\newcolumntype{C}[1]{>{\centering\let\newline\\\arraybackslash\hspace{0pt}}m{#1}}
\newcolumntype{R}[1]{>{\raggedleft\let\newline\\\arraybackslash\hspace{0pt}}m{#1}}
%  Same as L/C/R, but top-aligned in the row.
\newcolumntype{P}[1]{>{\raggedright\let\newline\\\arraybackslash\hspace{0pt}}p{#1}}
\newcolumntype{Q}[1]{>{\centering\let\newline\\\arraybackslash\hspace{0pt}}p{#1}}
\newcolumntype{S}[1]{>{\raggedleft\let\newline\\\arraybackslash\hspace{0pt}}p{#1}}


%% ---------------------------------------------------------------------
%%  8. Lists
%% ---------------------------------------------------------------------
%  shortlabels keeps the enumerate-package syntax  \begin{enumerate}[(a)]
\RequirePackage[shortlabels]{enumitem}
\setlist[itemize]{itemsep=0pt, topsep=0pt}
\setlist[enumerate]{itemsep=0pt, topsep=0pt}


%% ---------------------------------------------------------------------
%%  9. Sectioning, table of contents, spacing
%% ---------------------------------------------------------------------
\RequirePackage[compact]{titlesec}
\titleformat{\section}
  {\normalfont\fontsize{15}{15}\bfseries}{\thesection}{1em}{}
\titlespacing{\subsection}{0pt}{*0}{*0}
\RequirePackage[titletoc]{appendix}       % \begin{appendices} ... \end{appendices}
%  After \appendix, floats are numbered by appendix letter: Table A.1, Figure B.2.
\newcommand{\notes@appendixfloats}{%
  \setcounter{table}{0}%
  \setcounter{figure}{0}%
  \renewcommand{\thetable}{\thesection.\arabic{table}}%
  \renewcommand{\thefigure}{\thesection.\arabic{figure}}%
}
\let\notes@appendix\appendix
\renewcommand{\appendix}{\notes@appendix\notes@appendixfloats}
\AtBeginEnvironment{appendices}{\notes@appendixfloats}
\RequirePackage{setspace}
\setstretch{1.2}
\setlength{\parskip}{0.05in}
\hyphenpenalty=5000                       % strongly discourage hyphenation


%% ---------------------------------------------------------------------
%% 10. Code and algorithms
%% ---------------------------------------------------------------------
\RequirePackage{listings}
\RequirePackage{algorithm}
\RequirePackage{algpseudocode}


%% ---------------------------------------------------------------------
%% 11. Boxes and theorem-like environments
%% ---------------------------------------------------------------------
\RequirePackage{mdframed}
\RequirePackage{tikz}
\RequirePackage{tcolorbox}
\tcbuselibrary{theorems}

%  Bold heading on its own line, tight vertical spacing.
\newtheoremstyle{notesplain}
  {3pt}%          space above
  {3pt}%          space below
  {}%             body font
  {}%             indent
  {\bfseries}%    heading font
  {\\*[3pt]}%     punctuation after heading (line break)
  {.5em}%         space after heading
  {}%             heading spec
\theoremstyle{notesplain}

%  \begin{problem} ... \end{problem}: framed, numbered, kept on one page.
\newmdtheoremenv[skipabove=\topsep, skipbelow=\topsep, nobreak=true]{problem}{Problem}
%  \begin{boxsec} ... \end{boxsec}: framed block of text, may break across pages.
\newmdenv[skipabove=\topsep, skipbelow=\topsep]{boxsec}


%% ---------------------------------------------------------------------
%% 12. Document metadata
%% ---------------------------------------------------------------------
%  \title, \author and \date feed the running header and footer (section
%  14). Private copies are kept because article's \maketitle clears
%  \@title etc. afterwards. This must come before hyperref is loaded:
%  its pdfusetitle option wraps \title and \author to read the PDF
%  metadata, and it wraps whatever definition is current at that point.
\newcommand*{\notes@title}{}
\newcommand*{\notes@author}{}
\newcommand*{\notes@date}{\today}
\renewcommand*{\title}[1]{\gdef\@title{#1}\gdef\notes@title{#1}}
\renewcommand*{\author}[1]{\gdef\@author{#1}\gdef\notes@author{#1}}
\renewcommand*{\date}[1]{\gdef\@date{#1}\gdef\notes@date{#1}}
\let\@title\@empty                        % \maketitle then works even if
\let\@author\@empty                       % \title/\author are never given


%% ---------------------------------------------------------------------
%% 13. Bibliography, notes, hyperlinks
%% ---------------------------------------------------------------------
%  natbib works with both supplied styles, SageH (author-year) and SageV
%  (numeric); sort&compress turns [1,2,3] into [1-3].
\RequirePackage[round,sort&compress]{natbib}
\RequirePackage{endnotes}                 % \endnote{} ... \theendnotes
\RequirePackage{lastpage}                 % \pageref{LastPage} for "x of y"
%  hyperref goes last, as usual.
\RequirePackage[pdfusetitle]{hyperref}    % PDF title/author from \title, \author
\hypersetup{
  colorlinks=true,
  linkcolor=blue,      % Color of internal links (sections, pages, etc.)
  urlcolor=blue,      % Color of web URLs
  citecolor=blue,    % Color of citations (bibliography)
  filecolor=blue,  % Color of file links
  pdfview=Fit
}
%  \autoref prints "Section" for sections, subsections, and subsubsections.
%  Appendix sections print "Appendix".
\renewcommand{\sectionautorefname}{Section}
\renewcommand{\subsectionautorefname}{Section}
\renewcommand{\subsubsectionautorefname}{Section}
\renewcommand{\appendixautorefname}{Appendix}
%  Subsections of the appendix too: a label that starts with "app:" prints "Appendix A.1".
\NewCommandCopy{\notes@autoref}{\autoref}
\def\notes@ifapp#1app:#2\@nil{\ifx\relax#1\relax\expandafter\@firstoftwo\else\expandafter\@secondoftwo\fi}
\RenewDocumentCommand{\autoref}{s m}{%
  \notes@ifapp#2app:\@nil
    {\IfBooleanTF{#1}{Appendix~\ref*{#2}}{\hyperref[#2]{Appendix~\ref*{#2}}}}%
    {\IfBooleanTF{#1}{\notes@autoref*{#2}}{\notes@autoref{#2}}}}

%% ---------------------------------------------------------------------
%% 14. Headers and footers
%% ---------------------------------------------------------------------
\RequirePackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\notes@title}
\fancyhead[R]{\notes@author}
\fancyfoot[C]{\thepage\ of \pageref*{LastPage}}
\fancyfoot[R]{\ifx\notes@date\@empty\else{\tiny last revised: \notes@date}\fi}
\renewcommand*{\headrulewidth}{0.4pt}
%  Pages that request the `plain' style (e.g. the \maketitle page) keep
%  the same header and footer.
\fancypagestyle{plain}{}


%% ---------------------------------------------------------------------
%% 15. Shorthand macros
%% ---------------------------------------------------------------------
\newcommand{\HRule}{\rule{\linewidth}{0.5mm}}     % thick horizontal rule (title pages)
\newcommand{\hi}[1]{\colorbox{yellow}{#1}}        % yellow highlight
\newcommand{\hcyan}[1]{{\color{teal}#1}}           % teal text
\newcommand{\done}{\cellcolor{teal}done}           % shaded "done" table cell
\newcommand{\todo}{\textsf{\textbf{Todo: }}}       % inline to-do marker
\newcommand{\circled}[1]{%                         % text inside a drawn circle
  \tikz[baseline=(char.base)]{\node[shape=circle, draw, inner sep=2pt] (char) {#1};}}
\newcommand{\itemTri}{\item[$\triangleright$]}     % triangle bullet
\newcommand{\rr}{\raggedright}
\newcommand{\nl}{\tabularnewline}

\endinput
