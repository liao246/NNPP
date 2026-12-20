# Run with source in the Tcl Console of your open Vivado project.
# Locate files relative to this script, regardless of Vivado's working folder.
set rom_dir [file normalize [file join [file dirname [info script]] .. data rom]]
set rom_files [glob -nocomplain -directory $rom_dir *.hex]
if {[llength $rom_files] != 66} {
    error "Expected 66 ROM files in $rom_dir. Run sw/generate_rom_files.py first."
}
set new_rom_files {}
foreach rom_file $rom_files {
    if {[llength [get_files -quiet $rom_file]] == 0} {
        lappend new_rom_files $rom_file
    }
}
if {[llength $new_rom_files] > 0} {
    add_files -norecurse -fileset sources_1 $new_rom_files
}
foreach rom_file $rom_files {
    set_property file_type {Memory Initialization Files} [get_files $rom_file]
    set_property used_in_synthesis true [get_files $rom_file]
    set_property used_in_simulation true [get_files $rom_file]
}
update_compile_order -fileset sources_1
puts "Registered all 66 ROM files for synthesis and simulation."
