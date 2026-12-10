//! `#[derive(CatalogBin)]`: fields in declaration order, one byte per variant.

use proc_macro2::TokenStream as Tokens;
use quote::{format_ident, quote};
use syn::{Data, DeriveInput, Fields, Index};

use crate::author_attrs;

pub fn expand(input: &DeriveInput) -> syn::Result<Tokens> {
    let name = &input.ident;
    let mut generics = input.generics.clone();
    for param in generics.type_params_mut() {
        param
            .bounds
            .push(syn::parse_quote!(::managym_state::catalog_bin::CatalogBin));
    }
    let (impl_generics, _, _) = generics.split_for_impl();
    let (_, ty_generics, where_clause) = input.generics.split_for_impl();
    let trait_ = quote!(::managym_state::catalog_bin::CatalogBin);

    // Statements writing `values`, and the expression reading them back.
    let body = |path: Tokens, fields: &Fields| -> syn::Result<(Vec<Tokens>, Tokens, Tokens)> {
        let mut writes = Vec::new();
        let mut reads = Vec::new();
        let mut binds = Vec::new();
        for (index, field) in fields.iter().enumerate() {
            let runtime = author_attrs(&field.attrs)?.runtime;
            let bind = format_ident!("f{}", index);
            let member = match &field.ident {
                Some(ident) => quote!(#ident),
                None => {
                    let index = Index::from(index);
                    quote!(#index)
                }
            };
            if runtime {
                reads.push(quote!(#member: ::core::default::Default::default()));
            } else {
                reads.push(quote!(#member: #trait_::decode(input)));
                writes.push(quote!(#trait_::encode(#bind, out);));
                binds.push(quote!(#member: #bind));
            }
        }
        Ok((
            writes,
            quote!(#path { #(#reads),* }),
            quote!(#path { #(#binds,)* .. }),
        ))
    };

    let (encode, decode) = match &input.data {
        Data::Struct(data) => {
            let (writes, read, pattern) = body(quote!(Self), &data.fields)?;
            (quote!(let #pattern = self; #(#writes)*), read)
        }
        Data::Enum(data) => {
            if data.variants.len() > 256 {
                return Err(syn::Error::new(input.ident.span(), "too many variants"));
            }
            let mut writes = Vec::new();
            let mut reads = Vec::new();
            for (index, variant) in data.variants.iter().enumerate() {
                let tag = index as u8;
                let ident = &variant.ident;
                if author_attrs(&variant.attrs)?.runtime {
                    writes.push(quote!(Self::#ident { .. } => ::core::unreachable!(
                        "a card definition never holds this variant"
                    ),));
                    continue;
                }
                let (fields, read, pattern) = body(quote!(Self::#ident), &variant.fields)?;
                writes.push(quote!(#pattern => { out.push(#tag); #(#fields)* }));
                reads.push(quote!(#tag => #read,));
            }
            let owner = name.to_string();
            (
                quote!(match self { #(#writes)* }),
                quote!(match input.byte() { #(#reads)* _ => input.unknown(#owner) }),
            )
        }
        Data::Union(_) => {
            return Err(syn::Error::new(
                input.ident.span(),
                "CatalogBin does not support unions",
            ))
        }
    };

    Ok(quote! {
        impl #impl_generics #trait_ for #name #ty_generics #where_clause {
            #[allow(unused_variables)]
            fn encode(&self, out: &mut ::std::vec::Vec<u8>) {
                #encode
            }

            #[allow(unused_variables)]
            fn decode(input: &mut ::managym_state::catalog_bin::Reader) -> Self {
                #decode
            }
        }
    })
}
