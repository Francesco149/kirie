#!/bin/sh
# cut.sh: the page's fonts, cut from google/fonts (all under the Open Font License) to the letters a page in English needs.
# Titles and names: Sofia Sans Condensed Black Italic. Headings and buttons: its ExtraBold. Text: Zen Kaku Gothic New.
set -e
cd "$(dirname "$0")"; T=$(mktemp -d); G=https://raw.githubusercontent.com/google/fonts/main/ofl
U='U+0020-007E,U+00A0,U+00B7,U+00D7,U+2013,U+2014,U+2018,U+2019,U+201C,U+201D,U+2026,U+2192'
get() { curl -sSfL "$G/$1" -o "$T/$2"; }
cut_() { uvx --from 'fonttools[woff]' pyftsubset "$T/$1" --unicodes="$U" --flavor=woff2 --layout-features='*' --output-file="$2"; }
get 'sofiasanscondensed/SofiaSansCondensed%5Bwght%5D.ttf' s.ttf; get 'sofiasanscondensed/SofiaSansCondensed-Italic%5Bwght%5D.ttf' si.ttf
uvx --from fonttools fonttools varLib.instancer -q "$T/s.ttf" wght=800 -o "$T/s800.ttf"; uvx --from fonttools fonttools varLib.instancer -q "$T/si.ttf" wght=900 -o "$T/si900.ttf"
cut_ s800.ttf SofiaSansCondensed-ExtraBold.woff2; cut_ si900.ttf SofiaSansCondensed-BlackItalic.woff2
for w in Medium Black; do get "zenkakugothicnew/ZenKakuGothicNew-$w.ttf" "z$w.ttf"; cut_ "z$w.ttf" "ZenKakuGothicNew-$w.woff2"; done
get sofiasanscondensed/OFL.txt a.txt; get zenkakugothicnew/OFL.txt b.txt; cp "$T/a.txt" SofiaSansCondensed-OFL.txt; cp "$T/b.txt" ZenKakuGothicNew-OFL.txt
ls -la
