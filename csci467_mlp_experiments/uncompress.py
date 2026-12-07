from pathlib import Path

def decompress(raw):
    assert raw[:2] == b"\x1f\x9d"
    max_bits = raw[2] & 31
    block = bool(raw[2] & 128)
    data = memoryview(raw)[3:]
    width = 9
    offset = origin = 0
    table = [bytes([i]) for i in range(256)] + ([b""] if block else [])
    previous = None
    result = bytearray()
    def align():
        group = width * 8
        return origin + ((offset-origin + group-1)//group)*group
    while offset + width <= len(data)*8:
        if len(table) == (1<<width) and width < max_bits:
            offset = origin = align()
            width += 1
            if offset + width > len(data)*8:
                break
        byte = offset//8
        code = (int.from_bytes(data[byte:byte+3], "little") >> (offset%8)) & ((1<<width)-1)
        offset += width
        if block and code == 256:
            offset = origin = align()
            width = 9
            table = table[:257]
            previous = None
            continue
        if code < len(table):
            entry = table[code]
        elif code == len(table) and previous:
            entry = previous + previous[:1]
        else:
            raise ValueError((code,len(table),width,offset))
        result.extend(entry)
        if previous and len(table) < 1<<max_bits:
            table.append(previous+entry[:1])
        previous = entry
    return result

if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    out = here / 'raw'
    out.mkdir(exist_ok=True)
    sources = here.parent / 'dataset_467'
    for path in sources.rglob('*.Z'):
        data=decompress(path.read_bytes())
        (out/path.stem).write_bytes(data)
        print(path.stem,len(data),data[:90])
