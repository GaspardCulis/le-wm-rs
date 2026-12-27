{
  inputs = {
    # nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-parts.url = "github:hercules-ci/flake-parts";
    rust-flake = {
      url = "github:juspay/rust-flake";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = {
    self,
    nixpkgs,
    ...
  } @ inputs:
    inputs.flake-parts.lib.mkFlake {inherit inputs;} {
      imports = [
        inputs.rust-flake.flakeModules.default
        inputs.rust-flake.flakeModules.nixpkgs
      ];
      systems = ["x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin"];

      perSystem = {
        self',
        pkgs,
        lib,
        ...
      }: let
        buildInputs = with pkgs; [
          vulkan-loader

          cmake
          clang
          zlib
        ];
        crateNames = ["le-wm-rs"];
      in {
        rust-project = {
          src = self;
          toolchain = pkgs.rust-bin.nightly."latest".minimal.override {
            extensions = ["rust-src" "rust-analyzer" "clippy" "rustfmt"];
          };
          crates = lib.genAttrs crateNames (_: {
            autoWire = ["crate"];
            crane.args.buildInputs = buildInputs;
          });
        };

        devShells.default = pkgs.mkShell {
          inherit buildInputs;

          name = "le-wm-rs";

          inputsFrom = [
            self'.devShells.rust
          ];

          packages = with pkgs; [
            huggingface-cli
          ];

          env = {
            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath buildInputs;
            LIBCLANG_PATH = "${pkgs.libclang.lib}/lib";
          };
        };
      };
    };
}
