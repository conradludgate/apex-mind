{ pkgs ? import <nixpkgs> { } }:

# Use the developer's Rust toolchain alongside the native A01 prerequisites.
pkgs.mkShell {
  packages = with pkgs; [ cmake curl gnumake (python3.withPackages (ps: [ ps.numpy ])) ];
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ];
}
