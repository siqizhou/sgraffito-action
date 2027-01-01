$pdf_mode = 1;
$out_dir = 'outputs';
$aux_dir = 'outputs';

# bibtex runs in aux_dir, so keep the source folder on the search path
# for local files such as SageH.bst and notes.cls.
ensure_path('TEXINPUTS', './');
ensure_path('BSTINPUTS', './');
ensure_path('BIBINPUTS', './');
