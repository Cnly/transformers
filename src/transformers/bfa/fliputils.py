import os
import random
import re
from typing import Any, List, NamedTuple, Optional, Union, Dict, Iterable
from collections import defaultdict
import ctypes, ctypes.util
from elftools.elf.elffile import ELFFile

PROT_RWX = 0x1 | 0x2 | 0x4
PROT_RX = 0x1 | 0x4

libc = ctypes.CDLL(ctypes.util.find_library('c'), use_errno=True)
mprotect = libc.mprotect
mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
mprotect.restype = ctypes.c_int

class BitFlip(NamedTuple):
    byteidx: int  # Offset from start of ELF
    bitidx: int

    @staticmethod
    def new(byteidx: int, bitidx: int) -> 'BitFlip':
        """Create a new BitFlip with explicit values.

        Args:
            byteidx: Absolute offset from start of ELF
            bitidx: Index of bit to flip (0-7)
        """
        if isinstance(byteidx, str):
            byteidx = int(byteidx, 16)
        if isinstance(bitidx, str):
            bitidx = int(bitidx)
        assert 0 <= bitidx < 8
        return BitFlip(byteidx, bitidx)

class LoadedSectionInfo(NamedTuple):
    start: int  # The start address in memory
    size: int
    elf_offset: int  # The offset of the section in the executable
    orig_perms: int
    segment_start: int  # Start address of containing segment (page-aligned)
    segment_size: int  # Size of containing segment
    section_name: Optional[str]  # Name of the ELF section if matched

    def __str__(self) -> str:
        section_str = f"section='{self.section_name}', " if self.section_name else ""
        return f"LoadedSectionInfo({section_str}start=0x{self.start:x}, size=0x{self.size:x}, elf_offset=0x{self.elf_offset:x}, orig_perms={self.orig_perms}, segment_start=0x{self.segment_start:x}, segment_size=0x{self.segment_size:x})"

    def __repr__(self) -> str:
        return self.__str__()

    def set_segment_perms(self, new_perms: int):
        """Sets the permissions of the segment containing this section.

        Args:
            new_perms: New permissions to set (combination of PROT_READ/WRITE/EXEC)
        """
        # Use segment boundaries for mprotect since it requires page-aligned addresses
        ret = mprotect(self.segment_start, self.segment_size, new_perms)
        assert ret == 0, f'Failed to set permissions of section: {os.strerror(ctypes.get_errno())}'

    def new_flip(self, byteidx: int, bitidx: int) -> BitFlip:
        """Create a new BitFlip within this section."""
        return BitFlip.new(self.elf_offset + byteidx, bitidx)

    def random_flips(self, nflips: int) -> List[BitFlip]:
        """Create random bit flips within this section."""
        return [BitFlip(
            self.elf_offset + random.randrange(self.size),
            random.randrange(8)
        ) for _ in range(nflips)]

class LoadedLibInfo(NamedTuple):
    so_path: str
    base_addr: int  # The base address of the library in memory
    sections: List[LoadedSectionInfo]
    section_map: Dict[str, List[LoadedSectionInfo]]

    def get_sections(self, section_name: str) -> List[LoadedSectionInfo]:
        """Get sections with the exact section name.

        Args:
            section_name: Exact section name (e.g. '.text', '.data')

        Returns:
            List of sections with matching section name, empty list if none found
        """
        return self.section_map.get(section_name, [])

    def get_section(self, section_name: str) -> LoadedSectionInfo:
        """Get a single section with the exact section name.

        Args:
            section_name: Exact section name (e.g. '.text', '.data')

        Returns:
            A single section with matching section name, or None if none found
        """
        sections = self.get_sections(section_name)
        assert len(sections) <= 1, f'Multiple sections found for section name: {section_name}'
        return sections[0] if sections else None

    def apply_flips(self, flips: Iterable[BitFlip], quiet=True, recover_perms=True):
        """Apply bit flips to the library's memory.

        Args:
            flips: Bit flips to apply
            quiet: Whether to suppress output messages
            recover_perms: Whether to restore original permissions after flipping
        """
        # Group flips by section for efficient processing
        flips_by_section = defaultdict(list)
        for flip in flips:
            # Find which section this flip belongs to
            target_section = None
            for section in self.sections:
                if section.elf_offset <= flip.byteidx < section.elf_offset + section.size:
                    target_section = section
                    break
            if not target_section:
                raise ValueError(f"No section found for flip at offset 0x{flip.byteidx:x}")
            flips_by_section[target_section].append(flip)

        # Process each section
        with open('/proc/self/mem', 'rb+') as mem_file:
            for section, section_flips in flips_by_section.items():
                # Set section writable
                section.set_segment_perms(PROT_RWX)

                try:
                    # Read section content
                    mem_file.seek(section.start)
                    content = bytearray(mem_file.read(section.size))

                    # Apply flips
                    for flip in section_flips:
                        # Convert absolute offset to section-relative
                        rel_offset = flip.byteidx - section.elf_offset
                        old = content[rel_offset]
                        content[rel_offset] ^= 1 << flip.bitidx
                        if not quiet:
                            print(f'Flipped bit in byte (offset +0x{flip.byteidx:x}, bit {flip.bitidx}): {old:02x} -> {content[rel_offset]:02x}')

                    # Write back
                    mem_file.seek(section.start)
                    mem_file.write(content)

                finally:
                    # Restore permissions if requested
                    if recover_perms:
                        section.set_segment_perms(section.orig_perms)

    @staticmethod
    def new(so_pattern: str) -> 'LoadedLibInfo':
        """Constructs a LoadedLibInfo by reading all sections of a library matching the pattern from /proc/self/maps.

        Args:
            so_pattern: Regex pattern to match the library path in maps
        """
        # First find the actual library path from maps
        so_regex = re.compile(so_pattern)
        with open('/proc/self/maps', 'r') as maps_file:
            for line in maps_file:
                fields = line.split()
                if len(fields) < 6 or not so_regex.search(fields[5]):
                    continue
                so_path = fields[5]
                # Get base address from first matching section
                base_addr = int(fields[0].split('-')[0], 16)
                break

        assert so_path is not None, f'Could not find library matching pattern "{so_pattern}"'
        assert base_addr is not None, f'Could not find base address for library {so_path}'

        # Read the ELF file to get program headers and section information
        sections = []
        section_map = defaultdict(list)
        with open(so_path, 'rb') as f:
            elf = ELFFile(f)

            for segment in elf.iter_segments(type='PT_LOAD'):
                assert segment['p_align'] % 4096 == 0, 'Segment alignment must be page-aligned'

                # Calculate actual load address for PIC
                seg_vaddr = base_addr + segment['p_vaddr']

                # Convert permission string to integer flags
                perm_flags = 0
                if segment['p_flags'] & 0x4: perm_flags |= 0x1  # PF_R -> PROT_READ
                if segment['p_flags'] & 0x2: perm_flags |= 0x2  # PF_W -> PROT_WRITE
                if segment['p_flags'] & 0x1: perm_flags |= 0x4  # PF_X -> PROT_EXEC

                # Find sections contained in this segment
                for section in elf.iter_sections():
                    if not segment.section_in_segment(section):
                        continue

                    # Calculate section's actual load address
                    sec_vaddr = seg_vaddr + (section['sh_addr'] - segment['p_vaddr'])

                    new_section = LoadedSectionInfo(
                        start=sec_vaddr,
                        size=section['sh_size'],
                        elf_offset=section['sh_offset'],
                        orig_perms=perm_flags,
                        segment_start=seg_vaddr,
                        segment_size=segment['p_memsz'],
                        section_name=section.name
                    )
                    sections.append(new_section)
                    section_map[section.name].append(new_section)

        if not sections:
            raise RuntimeError(f'Could not find any sections for {so_path}')

        return LoadedLibInfo(so_path, base_addr, sections, dict(section_map))
