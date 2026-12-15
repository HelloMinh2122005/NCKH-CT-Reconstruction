# Cho phép build main.tex trực tiếp trong editor (LaTeX Workshop / latexmk):
# template svproc.cls nằm trong thư mục run .lab, không nằm cạnh main.tex.
ensure_path('TEXINPUTS', '../../../../.lab/20261215-cvc2027-paper/template//');
$pdf_mode = 1;
