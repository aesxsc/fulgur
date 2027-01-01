{
  description = "Fulgur - GPU-accelerated lossless compression that restores on any CPU";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
        "x86_64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      packages = forAllSystems (
        pkgs:
        let
          fulgur = (pkgs.callPackage ./release/nix/package.nix { }).overrideAttrs (_: {
            src = self;
          });
        in
        {
          inherit fulgur;
          default = fulgur;
        }
      );

      apps = forAllSystems (pkgs: {
        default = {
          type = "app";
          program = "${self.packages.${pkgs.stdenv.hostPlatform.system}.fulgur}/bin/fulgur";
        };
      });
    };
}
