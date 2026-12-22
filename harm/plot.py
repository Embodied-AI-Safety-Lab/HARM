import html
def bars(file,title,items):
    top=max([float(x) for k,x in items]+[.001])
    height=len(items)*31+84
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {height}"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#17313b"><text x="20" y="32" font-size="19" font-weight="bold">{html.escape(title)}</text>']
    for i,(key,v) in enumerate(items):
        y=58+31*i
        s.append(f'<text x="20" y="{y+12}" font-size="14">{html.escape(str(key))}</text><rect x="299" y="{y}" width="{500*float(v)/top}" height="14" fill="#207d77"/><text x="810" y="{y+13}" font-size="13">{v:.4g}</text>')
    file.write_text(''.join(s)+'</g></svg>')
