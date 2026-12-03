{
  description = "Plays Dominion Arena seats with the TGG Dominion app's own network and a search over Arena's engine";

  inputs = {
    dominion-arena.url = "github:colonelpanic8/dominion-arena";
    nixpkgs.follows = "dominion-arena/nixpkgs";
    fenix.follows = "dominion-arena/fenix";
    flake-utils.follows = "dominion-arena/flake-utils";
  };

  outputs = {
    self,
    nixpkgs,
    fenix,
    flake-utils,
    dominion-arena,
  }:
    flake-utils.lib.eachSystem ["x86_64-linux" "aarch64-linux"] (system: let
      pkgs = nixpkgs.legacyPackages.${system};
      inherit (pkgs) lib;
      toolchain = fenix.packages.${system}.stable.withComponents ["cargo" "clippy" "rustc" "rustfmt"];
      rustPlatform = pkgs.makeRustPlatform {
        cargo = toolchain;
        rustc = toolchain;
      };
      files = paths:
        lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions paths;
        };

      # The ARM program that loads libTGGAndroid.so; linked against stand-ins for
      # Android's libc and libdl, so it needs none of the app's files to build.
      oracle = pkgs.stdenvNoCC.mkDerivation {
        pname = "tgg-oracle";
        version = "0.1.0";
        src = files [./build_probe.sh ./probe/start.S ./probe/oracle.c ./probe/search.c ./probe/search.h ./probe/native_seat.c ./probe/stubs];
        buildPhase = ''
          CLANG=${pkgs.llvmPackages.clang-unwrapped}/bin/clang LLD=${pkgs.lld}/bin/ld.lld \
            OUT=$out/bin bash build_probe.sh
        '';
        dontInstall = true;
      };

      # The crate builds against dominion-arena's crates at ../../../dominion-arena, as it
      # does beside a checkout of it, so the source is laid out the same way.
      source = pkgs.runCommand "tgg-source" {} ''
        mkdir -p $out/projects/tgg-dominion
        cp -r ${files [./tgg/Cargo.toml ./tgg/Cargo.lock ./tgg/src ./tables]} $out/projects/tgg-dominion/model-re
        cp -r ${dominion-arena} $out/projects/dominion-arena
      '';
      unwrapped = rustPlatform.buildRustPackage {
        pname = "tgg-bot";
        version = "0.1.0";
        src = source;
        sourceRoot = "${source.name}/projects/tgg-dominion/model-re/tgg";
        cargoLock.lockFile = ./tgg/Cargo.lock;
        DOMINION_COMMIT = dominion-arena.rev or "";
        DOMINION_COMMIT_TIME = dominion-arena.lastModifiedDate or "";
        doCheck = false;
      };
      qemu = pkgs.qemu-user;

      # The app's own files (its network, libTGGAndroid.so and an Android system image)
      # are never packaged: tgg-bot reads them from --work.
      tgg-bot = pkgs.symlinkJoin {
        name = "tgg-bot-${unwrapped.version}";
        paths = [unwrapped];
        nativeBuildInputs = [pkgs.makeWrapper];
        postBuild = ''
          wrapProgram $out/bin/tgg-bot \
            --set-default TGG_ORACLE ${oracle}/bin/oracle \
            --set-default TGG_QEMU ${qemu} \
            --set-default TGG_QEMU_CLOSURE ${pkgs.closureInfo {rootPaths = [qemu];}}/store-paths \
            --prefix PATH : ${lib.makeBinPath [pkgs.bubblewrap]}
        '';
        meta.mainProgram = "tgg-bot";
      };
    in {
      packages = {
        default = tgg-bot;
        inherit tgg-bot oracle unwrapped;
      };
      checks.default = tgg-bot;
      devShells.default = pkgs.mkShell {
        packages = [toolchain pkgs.alejandra pkgs.bubblewrap];
      };
    });
}
